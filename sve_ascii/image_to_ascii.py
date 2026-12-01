"""Fast Shape-Vector + Edge-Orientation Image-to-ASCII converter (NumPy + PIL).

Converts B&W line-art sketches (e.g. from `sd-turbo`) into crisp, aligned 2D ASCII line art
in <15ms using 6-region spatial shape vectors (3x2 sub-cell ink density) + directional
Sobel edge orientation matching.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Curated clean line-art glyph palette (avoids noisy alphanumeric clutter)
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
    """Compute a 10-D shape + edge-orientation feature vector for an ink patch in [0, 1].

    - 6-D spatial ink density across a 3x2 grid (top/mid/bot x left/right)
    - 4-D directional gradient energy (horizontal, vertical, diag `/`, diag `\`)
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

    # Simple Sobel-like directional differences
    if h >= 3 and w >= 3:
        gx = np.abs(patch[:, 2:] - patch[:, :-2]).mean()  # vertical stroke has strong gx
        gy = np.abs(patch[2:, :] - patch[:-2, :]).mean()  # horizontal stroke has strong gy
        gd1 = np.abs(patch[2:, 2:] - patch[:-2, :-2]).mean()  # '/' stroke
        gd2 = np.abs(patch[2:, :-2] - patch[:-2, 2:]).mean()  # '\' stroke
    else:
        gx = gy = gd1 = gd2 = 0.0

    # Weight spatial geometry (1.0) + edge direction (0.65)
    return np.array(
        [*regions, gx * 0.65, gy * 0.65, gd1 * 0.65, gd2 * 0.65],
        dtype=np.float32,
    )


@lru_cache(maxsize=4)
def _build_glyph_bank(palette: str, cell_h: int = 16, cell_w: int = 8) -> Tuple[str, np.ndarray]:
    """Render every glyph in `palette` and compute its 10-D shape+edge feature vector."""
    font = _load_mono_font(size=cell_h)
    feats = []
    for ch in palette:
        img = Image.new("L", (cell_w, cell_h), color=255)
        draw = ImageDraw.Draw(img)
        draw.text((0, 0), ch, fill=0, font=font)
        arr = 1.0 - (np.asarray(img, dtype=np.float32) / 255.0)
        feats.append(_cell_feature_vector(arr))
    bank = np.stack(feats, axis=0)  # [K, 10]
    # Normalize non-space glyphs to match typical sketch contrast
    max_val = max(float(bank[:, :6].max()), 1e-5)
    bank[:, :6] = bank[:, :6] / max_val
    edge_max = max(float(bank[:, 6:].max()), 1e-5)
    bank[:, 6:] = (bank[:, 6:] / edge_max) * 0.65
    return palette, bank


def _crop_to_ink(ink: np.ndarray, threshold: float = 0.15, pad_frac: float = 0.05) -> np.ndarray:
    """Auto-crop empty white margins around the drawn subject."""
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


def image_to_ascii(
    image: Image.Image,
    width: int = 56,
    max_height: int = 34,
    ink_threshold: float = 0.18,
    gamma: float = 0.85,
    crisp_palette: bool = True,
) -> str:
    """Convert a PIL image (especially B&W line art) into crisp 2D ASCII art.

    Args:
        image: Input PIL image (RGB or L).
        width: Target character width (columns).
        max_height: Maximum number of text lines.
        ink_threshold: Pixels lighter than this ink level become pure white space.
        gamma: Contrast curve (<1.0 thickens faint ink lines slightly).
        crisp_palette: If True, uses a clean stroke-focused punctuation/symbol palette.
    """
    gray = image.convert("L")
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    ink = np.clip(1.0 - arr, 0.0, 1.0)

    # Auto-contrast & clean background noise
    p99 = float(np.percentile(ink, 99.5))
    if p99 > 0.1:
        ink = np.clip(ink / p99, 0.0, 1.0)
    ink = np.where(ink >= ink_threshold, ink, 0.0)
    ink = np.power(ink, gamma)

    ink = _crop_to_ink(ink, threshold=0.10)
    src_h, src_w = ink.shape

    # Monospace character aspect ratio (~2:1 tall:wide -> 0.48 height factor)
    cols = max(12, width)
    rows = max(6, min(max_height, int(round(cols * (src_h / max(1, src_w)) * 0.48))))

    cell_h, cell_w = 16, 8
    resized = Image.fromarray((ink * 255.0).astype(np.uint8), mode="L").resize(
        (cols * cell_w, rows * cell_h), Image.Resampling.BILINEAR
    )
    grid_ink = np.asarray(resized, dtype=np.float32) / 255.0

    palette_str = CRISP_STROKE_PALETTE if crisp_palette else LINE_ART_PALETTE
    palette, bank = _build_glyph_bank(palette_str, cell_h=cell_h, cell_w=cell_w)

    # Extract 10-D feature vector for every (row, col) cell
    cell_feats = np.zeros((rows * cols, 10), dtype=np.float32)
    idx = 0
    for r in range(rows):
        y0, y1 = r * cell_h, (r + 1) * cell_h
        for c in range(cols):
            x0, x1 = c * cell_w, (c + 1) * cell_w
            cell_feats[idx] = _cell_feature_vector(grid_ink[y0:y1, x0:x1])
            idx += 1

    # Normalize cell edge components to match bank scale
    c_edge_max = max(float(cell_feats[:, 6:].max()), 1e-5)
    cell_feats[:, 6:] = (cell_feats[:, 6:] / c_edge_max) * 0.65

    # Vectorized L2 nearest-neighbor matching against glyph bank
    # dist^2 = ||x||^2 + ||b||^2 - 2 x.b
    dists = (
        (cell_feats ** 2).sum(axis=1, keepdims=True)
        + (bank ** 2).sum(axis=1)[None, :]
        - 2.0 * (cell_feats @ bank.T)
    )
    best_ids = dists.argmin(axis=1).reshape(rows, cols)

    # Force nearly-empty cells to clean space ' '
    mean_ink = cell_feats[:, :6].mean(axis=1).reshape(rows, cols)
    best_ids = np.where(mean_ink < 0.04, 0, best_ids)

    lines = ["".join(palette[i] for i in row).rstrip() for row in best_ids]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)
