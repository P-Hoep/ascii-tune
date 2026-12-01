"""Optimized Shape-Vector + Single-Line Contour + 24-bit Color Image-to-ASCII converter.

Three clean, fast (<20ms) modes tuned for SD-Turbo line art & flat-color illustrations:
- `contour` (default for B&W): Produces razor-sharp **1-character-wide** outlines (`/ \\ | - _ ' . ,`)
  using morphological boundary thinning (no double/triple Sobel edges!).
- `hybrid` (default for `--color`): Combines crisp 1-char directional outlines on edges with smooth
  classic shading (`. : - = + * # % @`) on solid interiors — eliminates noisy `0O{}` clutter.
- `fill`: Pure 6-region spatial shape-vector matching with a clean stroke/density palette.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Clean palettes (no noisy circular `0O{}` clutter)
CLEAN_FILL_PALETTE = " .'`^\",:;~_-=+<>)(|/\\*#%@"
FULL_DENSITY_PALETTE = " .'`^\",:;Il!i~+_-?)(|/\\tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
SHADE_RAMP = " .:-=+*#%@"


def _load_mono_font(size: int = 16) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
        "/Library/Fonts/Courier New.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _cell_feature_vector(patch: np.ndarray) -> np.ndarray:
    r"""Compute a 10-D shape + edge-orientation feature vector for an ink patch in [0, 1]."""
    h, w = patch.shape
    r1, r2 = max(1, h // 3), max(2, (2 * h) // 3)
    c1 = max(1, w // 2)

    regions = [
        patch[:r1, :c1].mean(),
        patch[:r1, c1:].mean(),
        patch[r1:r2, :c1].mean(),
        patch[r1:r2, c1:].mean(),
        patch[r2:, :c1].mean(),
        patch[r2:, c1:].mean(),
    ]

    if h >= 3 and w >= 3:
        gx = np.abs(patch[:, 2:] - patch[:, :-2]).mean()
        gy = np.abs(patch[2:, :] - patch[:-2, :]).mean()
        gd1 = np.abs(patch[2:, 2:] - patch[:-2, :-2]).mean()
        gd2 = np.abs(patch[2:, :-2] - patch[:-2, 2:]).mean()
    else:
        gx = gy = gd1 = gd2 = 0.0

    return np.array(
        [*regions, gx * 0.65, gy * 0.65, gd1 * 0.65, gd2 * 0.65],
        dtype=np.float32,
    )


@lru_cache(maxsize=4)
def _build_glyph_bank(palette: str, cell_h: int = 16, cell_w: int = 8) -> Tuple[str, np.ndarray]:
    font = _load_mono_font(size=cell_h)
    feats = []
    for ch in palette:
        img = Image.new("L", (cell_w, cell_h), color=255)
        draw = ImageDraw.Draw(img)
        draw.text((0, 0), ch, fill=0, font=font)
        arr = 1.0 - (np.asarray(img, dtype=np.float32) / 255.0)
        feats.append(_cell_feature_vector(arr))
    bank = np.stack(feats, axis=0)
    max_val = max(float(bank[:, :6].max()), 1e-5)
    bank[:, :6] = bank[:, :6] / max_val
    edge_max = max(float(bank[:, 6:].max()), 1e-5)
    bank[:, 6:] = (bank[:, 6:] / edge_max) * 0.65
    return palette, bank


def _estimate_bg_rgb(rgb: np.ndarray) -> np.ndarray:
    """Estimate background RGB from the outer border pixels of an [H, W, 3] float image."""
    if rgb.ndim != 3 or rgb.shape[0] < 8 or rgb.shape[1] < 8:
        return np.array([1.0, 1.0, 1.0], dtype=np.float32)
    b = max(2, min(rgb.shape[0], rgb.shape[1]) // 20)
    border = np.concatenate(
        [
            rgb[:b, :, :].reshape(-1, 3),
            rgb[-b:, :, :].reshape(-1, 3),
            rgb[:, :b, :].reshape(-1, 3),
            rgb[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(border, axis=0).astype(np.float32)
    # Only treat border as background if it is relatively light (luma > 0.65)
    if float(med.mean()) > 0.65:
        return med
    return np.array([1.0, 1.0, 1.0], dtype=np.float32)


def _foreground_signal(rgb: np.ndarray, bg_rgb: np.ndarray | None = None) -> np.ndarray:
    """Compute foreground strength in [0, 1] relative to the estimated background color.

    Eliminates pale sky / off-white background clutter while preserving yellow/blue/cream subjects.
    """
    if bg_rgb is None:
        bg_rgb = _estimate_bg_rgb(rgb) if rgb.ndim == 3 else np.array([1.0, 1.0, 1.0], dtype=np.float32)
    # Euclidean distance from background color + darkness
    diff = np.linalg.norm(rgb - bg_rgb, axis=-1) / 1.7320508
    darkness = np.clip(1.0 - rgb.mean(axis=-1), 0.0, 1.0)
    return np.clip(np.maximum(diff * 1.45, darkness * 0.90), 0.0, 1.0)


def _crop_to_foreground(
    rgb: np.ndarray,
    fg: np.ndarray,
    threshold: float = 0.14,
    pad_frac: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray]:
    mask = fg > threshold
    if not mask.any():
        return rgb, fg
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = fg.shape
    py = max(4, int((y1 - y0) * pad_frac))
    px = max(4, int((x1 - x0) * pad_frac))
    sl_y = slice(max(0, y0 - py), min(h, y1 + py))
    sl_x = slice(max(0, x0 - px), min(w, x1 + px))
    return rgb[sl_y, sl_x], fg[sl_y, sl_x]


def _sobel_gradients(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p = np.pad(arr, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return gx, gy


def _erode_binary(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Fast 3x3 binary erosion in pure NumPy."""
    out = mask.copy()
    for _ in range(iterations):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
            & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
            & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
        )
    return out


def _orientation_char(angle_deg: float, strength: float, rel_y: float = 0.5) -> str:
    """Map a stroke tangent angle in [0, 180) to a crisp 1-char ASCII line glyph."""
    if 67.5 <= angle_deg < 112.5:
        return "|" if strength > 0.30 else ":"
    if angle_deg < 22.5 or angle_deg >= 157.5:
        if rel_y < 0.33:
            return "'" if strength < 0.45 else "^"
        if rel_y > 0.67:
            return "." if strength < 0.40 else "_"
        return "-" if strength > 0.30 else "~"
    if 112.5 <= angle_deg < 157.5:
        return "/"
    return "\\"


def _compute_cell_orientation_and_mask(
    fg: np.ndarray,
    cols: int,
    rows: int,
    contour_only: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-cell (is_edge, is_fill, tangent_angle, strength, rel_y) cleanly without double edges.

    Key trick:
    - Computes cell-resolution ink map (`rows x cols`) AND high-res Sobel orientation.
    - On already-hollow line art, draws 1-char strokes directly along the ink cells (NO double-edge halo!).
    - On solid filled shapes, hollows out interior cells using 1-cell morphological erosion in `contour`
      mode, or shades them cleanly in `hybrid` mode!
    """
    # 1. Cell-level mean foreground density [rows, cols]
    fg_pil = Image.fromarray((np.clip(fg, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    cell_fg = np.asarray(fg_pil.resize((cols, rows), Image.Resampling.BOX), dtype=np.float32) / 255.0

    # 2. High-res (4x) map for accurate stroke tangent angle & vertical sub-cell position
    sub_h, sub_w = 4, 4
    hi = np.asarray(
        fg_pil.filter(ImageFilter.GaussianBlur(radius=0.8)).resize(
            (cols * sub_w, rows * sub_h), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0

    gx, gy = _sobel_gradients(hi)
    mag = np.hypot(gx, gy)
    p99 = float(np.percentile(mag, 99.0))
    if p99 > 1e-5:
        mag = np.clip(mag / p99, 0.0, 1.0)

    # Active foreground cells (adaptive threshold)
    fg_active = cell_fg > 0.12
    # Deep interior cells: completely surrounded by solid foreground on all 8 neighbors
    solid_interior = _erode_binary(cell_fg > 0.42, iterations=1)

    # Build character grid
    chars = np.full((rows, cols), " ", dtype="<U1")
    for r in range(rows):
        y0, y1 = r * sub_h, (r + 1) * sub_h
        for c in range(cols):
            if not fg_active[r, c]:
                continue
            x0, x1 = c * sub_w, (c + 1) * sub_w
            m_cell = mag[y0:y1, x0:x1]
            e_strength = float(m_cell.max())

            # Check if this cell is an interior fill cell vs. a contour/stroke cell
            if solid_interior[r, c] and e_strength < 0.45:
                if contour_only:
                    continue
                # Smooth interior shading (hybrid mode)
                shade_idx = int(np.clip(cell_fg[r, c] * (len(SHADE_RAMP) - 1), 1, len(SHADE_RAMP) - 1))
                chars[r, c] = SHADE_RAMP[shade_idx]
                continue

            # Contour / stroke cell: pick dominant stroke direction from structure tensor
            # Structure tensor (Jxx, Jyy, Jxy) averages orientation cleanly across both sides of a thin line!
            gxc = gx[y0:y1, x0:x1]
            gyc = gy[y0:y1, x0:x1]
            jxx = float((gxc * gxc).sum())
            jyy = float((gyc * gyc).sum())
            jxy = float((gxc * gyc).sum())

            # Principal gradient direction from 2x2 structure tensor
            grad_angle = 0.5 * np.degrees(np.arctan2(2.0 * jxy, jxx - jyy))
            tangent_angle = (grad_angle + 90.0) % 180.0

            # Vertical center of mass of ink inside the cell (for '^' vs '-' vs '_')
            hi_cell = hi[y0:y1, x0:x1]
            row_mass = hi_cell.sum(axis=1)
            total_mass = float(row_mass.sum())
            if total_mass > 1e-5:
                rel_y = float((row_mass * np.linspace(0.0, 1.0, sub_h)).sum() / total_mass)
            else:
                rel_y = 0.5

            # Small isolated dark dot (like an eye: surrounded mostly by empty space) -> 'o'
            n_active_nb = int(
                fg_active[max(0, r - 1) : min(rows, r + 2), max(0, c - 1) : min(cols, c + 2)].sum()
            ) - 1
            if cell_fg[r, c] > 0.55 and e_strength < 0.35 and n_active_nb <= 3:
                chars[r, c] = "o"
            elif not contour_only and e_strength < 0.20 and cell_fg[r, c] > 0.35:
                shade_idx = int(np.clip(cell_fg[r, c] * (len(SHADE_RAMP) - 1), 1, len(SHADE_RAMP) - 1))
                chars[r, c] = SHADE_RAMP[shade_idx]
            else:
                chars[r, c] = _orientation_char(tangent_angle, max(e_strength, float(cell_fg[r, c])), rel_y)

    return chars, cell_fg, fg_active, solid_interior


def _sample_vivid_cell_rgb(
    rgb_cropped: np.ndarray,
    rows: int,
    cols: int,
    sat_boost: float = 1.35,
    min_luma_for_dark_term: int = 115,
) -> np.ndarray:
    """Sample crisp, non-washed-out RGB per (row, col) cell by excluding background pixels."""
    h, w, _ = rgb_cropped.shape
    bg_rgb = _estimate_bg_rgb(rgb_cropped)
    out_rgb = np.full((rows, cols, 3), 210, dtype=np.uint8)

    for r in range(rows):
        y0 = int(r * h / rows)
        y1 = max(y0 + 1, int((r + 1) * h / rows))
        for c in range(cols):
            x0 = int(c * w / cols)
            x1 = max(x0 + 1, int((c + 1) * w / cols))
            patch = rgb_cropped[y0:y1, x0:x1].reshape(-1, 3)  # [M, 3] in [0, 1]
            fg_p = _foreground_signal(patch, bg_rgb=bg_rgb)
            max_fg = float(fg_p.max())
            if max_fg < 0.08:
                continue
            # Only average true foreground pixels (>= 55% of cell max) so background never bleeds in!
            sel = fg_p >= (max_fg * 0.55)
            col = patch[sel].mean(axis=0)  # [3] in [0, 1]

            # Boost saturation gently so terminal colors pop
            gray = float(col.mean())
            col = np.clip(gray + (col - gray) * sat_boost, 0.0, 1.0)
            rgb_u8 = (col * 255.0).astype(np.float32)

            # Lift near-black neutral outlines slightly so they stay legible on dark terminals
            luma = float(0.299 * rgb_u8[0] + 0.587 * rgb_u8[1] + 0.114 * rgb_u8[2])
            if luma < min_luma_for_dark_term and float(col.max() - col.min()) < 0.18:
                rgb_u8 = np.clip(rgb_u8 + (min_luma_for_dark_term - luma), 0, 255)

            out_rgb[r, c] = rgb_u8.astype(np.uint8)

    return out_rgb


def image_to_ascii(
    image: Image.Image,
    width: int = 56,
    max_height: int = 34,
    ink_threshold: float = 0.14,
    gamma: float = 0.90,
    crisp_palette: bool = True,
    mode: str = "contour",
) -> str:
    """Convert a PIL image into crisp 2D ASCII art (`mode`: 'contour', 'hybrid', or 'fill')."""
    rgb_img = image.convert("RGB")
    rgb = np.asarray(rgb_img, dtype=np.float32) / 255.0
    fg = _foreground_signal(rgb)

    p99 = float(np.percentile(fg, 99.5))
    if p99 > 0.1:
        fg = np.clip(fg / p99, 0.0, 1.0)
    fg = np.where(fg >= ink_threshold, fg, 0.0)
    fg = np.power(fg, gamma)

    _, fg = _crop_to_foreground(rgb, fg, threshold=0.10)
    src_h, src_w = fg.shape

    cols = max(12, width)
    rows = max(6, min(max_height, int(round(cols * (src_h / max(1, src_w)) * 0.48))))

    if mode in ("contour", "hybrid"):
        chars, _, _, _ = _compute_cell_orientation_and_mask(
            fg, cols=cols, rows=rows, contour_only=(mode == "contour")
        )
        lines = ["".join(row).rstrip() for row in chars]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        return "\n".join(lines)

    # Pure shape-vector fill mode
    cell_h, cell_w = 16, 8
    resized = Image.fromarray((fg * 255.0).astype(np.uint8), mode="L").resize(
        (cols * cell_w, rows * cell_h), Image.Resampling.BILINEAR
    )
    grid_ink = np.asarray(resized, dtype=np.float32) / 255.0

    palette_str = CLEAN_FILL_PALETTE if crisp_palette else FULL_DENSITY_PALETTE
    palette, bank = _build_glyph_bank(palette_str, cell_h=cell_h, cell_w=cell_w)

    cell_feats = np.zeros((rows * cols, 10), dtype=np.float32)
    idx = 0
    for r in range(rows):
        y0, y1 = r * cell_h, (r + 1) * cell_h
        for c in range(cols):
            x0, x1 = c * cell_w, (c + 1) * cell_w
            cell_feats[idx] = _cell_feature_vector(grid_ink[y0:y1, x0:x1])
            idx += 1

    c_edge_max = max(float(cell_feats[:, 6:].max()), 1e-5)
    cell_feats[:, 6:] = (cell_feats[:, 6:] / c_edge_max) * 0.65

    dists = (
        (cell_feats ** 2).sum(axis=1, keepdims=True)
        + (bank ** 2).sum(axis=1)[None, :]
        - 2.0 * (cell_feats @ bank.T)
    )
    best_ids = dists.argmin(axis=1).reshape(rows, cols)

    mean_ink = cell_feats[:, :6].mean(axis=1).reshape(rows, cols)
    best_ids = np.where(mean_ink < 0.05, 0, best_ids)

    lines = ["".join(palette[i] for i in row).rstrip() for row in best_ids]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def image_to_color_ascii(
    image: Image.Image,
    width: int = 56,
    max_height: int = 34,
    mode: str = "hybrid",
    crisp_palette: bool = True,
    ink_threshold: float = 0.14,
) -> Tuple[str, List[List[Tuple[str, Tuple[int, int, int]]]]]:
    """Convert an RGB image into vivid 24-bit Truecolor ANSI ASCII + structured (char, rgb) grid.

    Guarantees exact 1:1 alignment between every character cell and its sampled RGB color.
    """
    rgb_img = image.convert("RGB")
    rgb = np.asarray(rgb_img, dtype=np.float32) / 255.0
    bg_rgb = _estimate_bg_rgb(rgb)
    fg = _foreground_signal(rgb, bg_rgb=bg_rgb)

    p99 = float(np.percentile(fg, 99.5))
    if p99 > 0.1:
        fg = np.clip(fg / p99, 0.0, 1.0)
    fg = np.where(fg >= ink_threshold, fg, 0.0)
    fg = np.power(fg, 0.90)

    # Single shared crop for BOTH rgb and fg so rows/cols match 1:1!
    rgb_cropped, fg_cropped = _crop_to_foreground(rgb, fg, threshold=0.10)
    src_h, src_w = fg_cropped.shape
    cols = max(12, width)
    rows = max(6, min(max_height, int(round(cols * (src_h / max(1, src_w)) * 0.48))))

    if mode in ("contour", "hybrid"):
        chars, _, _, _ = _compute_cell_orientation_and_mask(
            fg_cropped, cols=cols, rows=rows, contour_only=(mode == "contour")
        )
        raw_lines = ["".join(row).rstrip() for row in chars]
    else:
        cell_h, cell_w = 16, 8
        resized = Image.fromarray((fg_cropped * 255.0).astype(np.uint8), mode="L").resize(
            (cols * cell_w, rows * cell_h), Image.Resampling.BILINEAR
        )
        grid_ink = np.asarray(resized, dtype=np.float32) / 255.0
        palette_str = CLEAN_FILL_PALETTE if crisp_palette else FULL_DENSITY_PALETTE
        palette, bank = _build_glyph_bank(palette_str, cell_h=cell_h, cell_w=cell_w)
        cell_feats = np.zeros((rows * cols, 10), dtype=np.float32)
        idx = 0
        for r in range(rows):
            y0, y1 = r * cell_h, (r + 1) * cell_h
            for c in range(cols):
                x0, x1 = c * cell_w, (c + 1) * cell_w
                cell_feats[idx] = _cell_feature_vector(grid_ink[y0:y1, x0:x1])
                idx += 1
        c_edge_max = max(float(cell_feats[:, 6:].max()), 1e-5)
        cell_feats[:, 6:] = (cell_feats[:, 6:] / c_edge_max) * 0.65
        dists = (
            (cell_feats ** 2).sum(axis=1, keepdims=True)
            + (bank ** 2).sum(axis=1)[None, :]
            - 2.0 * (cell_feats @ bank.T)
        )
        best_ids = dists.argmin(axis=1).reshape(rows, cols)
        mean_ink = cell_feats[:, :6].mean(axis=1).reshape(rows, cols)
        best_ids = np.where(mean_ink < 0.05, 0, best_ids)
        raw_lines = ["".join(palette[i] for i in row).rstrip() for row in best_ids]

    # Sample RGB on the EXACT same (rows, cols) grid before trimming empty top/bottom rows
    cell_rgb = _sample_vivid_cell_rgb(rgb_cropped, rows=rows, cols=cols)

    # Trim empty top/bottom rows synchronously on BOTH lines and cell_rgb
    r_start = 0
    while r_start < rows and not raw_lines[r_start].strip():
        r_start += 1
    r_end = rows
    while r_end > r_start and not raw_lines[r_end - 1].strip():
        r_end -= 1

    if r_start >= r_end:
        return "", []

    ansi_lines = []
    color_grid = []
    for r in range(r_start, r_end):
        ln = raw_lines[r]
        row_ansi = []
        row_cells = []
        for c, ch in enumerate(ln):
            if ch == " ":
                row_ansi.append(" ")
                row_cells.append((" ", (255, 255, 255)))
            else:
                R, G, B = int(cell_rgb[r, c, 0]), int(cell_rgb[r, c, 1]), int(cell_rgb[r, c, 2])
                row_ansi.append(f"\033[38;2;{R};{G};{B}m{ch}\033[0m")
                row_cells.append((ch, (R, G, B)))
        ansi_lines.append("".join(row_ansi))
        color_grid.append(row_cells)

    return "\n".join(ansi_lines), color_grid


def render_color_ascii_to_image(
    color_grid: List[List[Tuple[str, Tuple[int, int, int]]]],
    font_size: int = 16,
    padding: int = 14,
    bg_color: Tuple[int, int, int] = (24, 24, 28),
) -> Image.Image:
    """Render a structured (char, rgb) grid onto a clean PNG image."""
    font = _load_mono_font(size=font_size)
    rows = max(1, len(color_grid))
    cols = max((len(r) for r in color_grid), default=1)
    char_w = max(8, int(font_size * 0.62))
    char_h = max(12, int(font_size * 1.25))

    img = Image.new("RGB", (cols * char_w + padding * 2, rows * char_h + padding * 2), color=bg_color)
    draw = ImageDraw.Draw(img)
    for r, row in enumerate(color_grid):
        y = padding + r * char_h
        for c, (ch, rgb) in enumerate(row):
            if ch != " ":
                draw.text((padding + c * char_w, y), ch, fill=rgb, font=font)
    return img
