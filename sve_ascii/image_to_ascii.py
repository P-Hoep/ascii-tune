"""Fast Shape-Vector + Contour-Orientation Image-to-ASCII converter (NumPy + PIL).

Supports two modes:
- `contour` (default): Extracts clean hollow edges from B&W line art (even if SD-Turbo
  draws a filled silhouette!) and maps Sobel edge orientation directly to crisp classic
  ASCII line-art strokes (`|`, `-`, `_`, `/`, `\\`, `'`, `.`, `,`, `^`, `o`).
- `fill`: 6-region spatial shape-vector + edge-orientation matching for bold silhouette art.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

LINE_ART_PALETTE = " .'`^\",:;Il!i~+_-?][}{1)(|/\\tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
CRISP_STROKE_PALETTE = " .'`^\",:;~_-=+<>)(|/\\[]{}oO0*#@"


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
    r"""Compute a 10-D shape + edge-orientation feature vector for an ink patch in [0, 1].

    - 6-D spatial ink density across a 3x2 grid (top/mid/bot x left/right)
    - 4-D directional gradient energy (horizontal, vertical, diag '/', diag '\')
    """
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


def _crop_to_ink(ink: np.ndarray, threshold: float = 0.15, pad_frac: float = 0.05) -> np.ndarray:
    mask = ink > threshold
    if not mask.any():
        return ink
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = ink.shape
    py = max(4, int((y1 - y0) * pad_frac))
    px = max(4, int((x1 - x0) * pad_frac))
    return ink[max(0, y0 - py) : min(h, y1 + py), max(0, x0 - px) : min(w, x1 + px)]


def _sobel_gradients(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Sobel Gx and Gy on a 2D float array."""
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


def _image_to_contour_ascii(
    ink: np.ndarray,
    cols: int,
    rows: int,
    edge_threshold: float = 0.20,
) -> str:
    """Convert ink image to pure thin-outline ASCII using Sobel edge orientation.

    Automatically hollows out any solid black fills into clean `/ \\ | - _ ' .` strokes!
    """
    # Slight Gaussian smoothing reduces pixel staircasing before Sobel
    pil_ink = Image.fromarray((ink * 255.0).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=1.0)
    )
    cell_h, cell_w = 8, 4
    resized = pil_ink.resize((cols * cell_w, rows * cell_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    gx, gy = _sobel_gradients(arr)
    mag = np.hypot(gx, gy)
    p99 = float(np.percentile(mag, 99.2))
    if p99 > 1e-5:
        mag = np.clip(mag / p99, 0.0, 1.0)

    lines = []
    for r in range(rows):
        y0, y1 = r * cell_h, (r + 1) * cell_h
        row_chars = []
        for c in range(cols):
            x0, x1 = c * cell_w, (c + 1) * cell_w
            m_cell = mag[y0:y1, x0:x1]
            strength = float(m_cell.max())
            if strength < edge_threshold:
                # Subtle dot if it's a tiny isolated ink speck (e.g. an eye!)
                ink_cell = arr[y0:y1, x0:x1]
                ink_mean = float(ink_cell.mean())
                if 0.25 < ink_mean < 0.75 and float(ink_cell.max()) > 0.7:
                    row_chars.append("o" if ink_mean > 0.45 else ".")
                else:
                    row_chars.append(" ")
                continue

            # Pick dominant edge pixel in the cell for crisp orientation
            iy, ix = np.unravel_index(int(m_cell.argmax()), m_cell.shape)
            dx = float(gx[y0 + iy, x0 + ix])
            dy = float(gy[y0 + iy, x0 + ix])
            # Tangent angle of the stroke (perpendicular to gradient) in [0, 180)
            angle = (np.degrees(np.arctan2(dy, dx)) + 90.0) % 180.0

            # Vertical stroke (~90 deg)
            if 67.5 <= angle < 112.5:
                row_chars.append("|" if strength > 0.38 else ":")
            # Horizontal stroke (~0 or 180 deg): distinguish top vs mid vs bottom of cell
            elif angle < 22.5 or angle >= 157.5:
                if iy < cell_h // 3:
                    row_chars.append("'" if strength < 0.45 else "^")
                elif iy >= (2 * cell_h) // 3:
                    row_chars.append("." if strength < 0.40 else "_")
                else:
                    row_chars.append("-" if strength > 0.35 else "~")
            # Forward slash '/' (~135 deg in image coords where y goes down)
            elif 112.5 <= angle < 157.5:
                row_chars.append("/" if strength > 0.35 else "'")
            # Backslash '\' (~45 deg in image coords where y goes down)
            else:
                row_chars.append("\\" if strength > 0.35 else ",")

        lines.append("".join(row_chars).rstrip())

    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def image_to_ascii(
    image: Image.Image,
    width: int = 56,
    max_height: int = 34,
    ink_threshold: float = 0.18,
    gamma: float = 0.85,
    crisp_palette: bool = True,
    mode: str = "contour",
) -> str:
    """Convert a PIL image (especially B&W line art) into crisp 2D ASCII art.

    Args:
        image: Input PIL image (RGB or L).
        width: Target character width (columns).
        max_height: Maximum number of text lines.
        ink_threshold: Pixels lighter than this ink level become pure white space.
        gamma: Contrast curve (<1.0 thickens faint ink lines slightly).
        crisp_palette: Used in `fill` mode for stroke-focused punctuation/symbols.
        mode: `"contour"` (clean hollow line-art strokes `/ \\ | - _`) or `"fill"` (shape-vector silhouette).
    """
    gray = image.convert("L")
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    ink = np.clip(1.0 - arr, 0.0, 1.0)

    p99 = float(np.percentile(ink, 99.5))
    if p99 > 0.1:
        ink = np.clip(ink / p99, 0.0, 1.0)
    ink = np.where(ink >= ink_threshold, ink, 0.0)
    ink = np.power(ink, gamma)

    ink = _crop_to_ink(ink, threshold=0.10)
    src_h, src_w = ink.shape

    cols = max(12, width)
    rows = max(6, min(max_height, int(round(cols * (src_h / max(1, src_w)) * 0.48))))

    if mode == "contour":
        return _image_to_contour_ascii(ink, cols=cols, rows=rows)

    cell_h, cell_w = 16, 8
    resized = Image.fromarray((ink * 255.0).astype(np.uint8), mode="L").resize(
        (cols * cell_w, rows * cell_h), Image.Resampling.BILINEAR
    )
    grid_ink = np.asarray(resized, dtype=np.float32) / 255.0

    palette_str = CRISP_STROKE_PALETTE if crisp_palette else LINE_ART_PALETTE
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
    best_ids = np.where(mean_ink < 0.04, 0, best_ids)

    lines = ["".join(palette[i] for i in row).rstrip() for row in best_ids]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _crop_rgb_to_subject(
    rgb: np.ndarray,
    bg_threshold: float = 0.90,
    pad_frac: float = 0.05,
) -> np.ndarray:
    """Auto-crop pure white background margins from an RGB float image in [0, 1]."""
    # Any pixel noticeably darker or more colorful than pure white counts as subject
    non_white = (rgb.min(axis=-1) < bg_threshold) | ((rgb.max(axis=-1) - rgb.min(axis=-1)) > 0.08)
    if not non_white.any():
        return rgb
    ys, xs = np.where(non_white)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = rgb.shape[:2]
    py = max(4, int((y1 - y0) * pad_frac))
    px = max(4, int((x1 - x0) * pad_frac))
    return rgb[max(0, y0 - py) : min(h, y1 + py), max(0, x0 - px) : min(w, x1 + px)]


def image_to_color_ascii(
    image: Image.Image,
    width: int = 56,
    max_height: int = 34,
    mode: str = "contour",
    crisp_palette: bool = True,
) -> Tuple[str, list[list[Tuple[str, Tuple[int, int, int]]]]]:
    """Convert an RGB image into 24-bit Truecolor ANSI ASCII art + structured (char, rgb) grid.

    Returns:
        (ansi_text, color_grid) where `ansi_text` renders in full RGB in macOS Terminal/iTerm2/VS Code,
        and `color_grid` can be passed to `render_color_ascii_to_image`.
    """
    rgb_img = image.convert("RGB")
    rgb = np.asarray(rgb_img, dtype=np.float32) / 255.0
    rgb_cropped = _crop_rgb_to_subject(rgb)

    # Convert cropped RGB back to PIL so char layout aligns 1:1 with color cells
    cropped_pil = Image.fromarray((rgb_cropped * 255.0).astype(np.uint8), mode="RGB")
    plain = image_to_ascii(
        cropped_pil,
        width=width,
        max_height=max_height,
        crisp_palette=crisp_palette,
        mode=mode,
    )
    plain_lines = plain.split("\n")
    rows = len(plain_lines)
    cols = max((len(ln) for ln in plain_lines), default=1)
    if rows == 0 or cols == 0:
        return "", []

    # Sample exact RGB color for every (row, col) cell
    small_rgb = np.asarray(
        cropped_pil.resize((cols, rows), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )  # [rows, cols, 3]

    ansi_lines = []
    color_grid = []
    for r, ln in enumerate(plain_lines):
        row_ansi = []
        row_cells = []
        for c, ch in enumerate(ln):
            if ch == " ":
                row_ansi.append(" ")
                row_cells.append((" ", (255, 255, 255)))
            else:
                R, G, B = int(small_rgb[r, c, 0]), int(small_rgb[r, c, 1]), int(small_rgb[r, c, 2])
                row_ansi.append(f"\033[38;2;{R};{G};{B}m{ch}\033[0m")
                row_cells.append((ch, (R, G, B)))
        ansi_lines.append("".join(row_ansi))
        color_grid.append(row_cells)

    return "\n".join(ansi_lines), color_grid


def render_color_ascii_to_image(
    color_grid: list[list[Tuple[str, Tuple[int, int, int]]]],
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

