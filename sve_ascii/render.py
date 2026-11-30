"""ASCII art to image rendering utilities (R(a_i) -> I_i).

Used for:
- Stage I (Variable Style Analysis) and Stage III (Visual Feedback Refinement)
- Appendix C.1 multi-modal VLM-as-Judge evaluation
- Side-by-side visual inspection in Google Colab
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

# Common monospace font paths across Ubuntu/Colab, macOS, and Windows
_MONOSPACE_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Courier.dfont",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/cour.ttf",
]


def load_monospace_font(
    font_size: int = 18,
    font_path: Optional[str] = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp monospace font, falling back to Pillow's default font."""
    candidates = [font_path] if font_path else []
    candidates.extend(_MONOSPACE_FONT_CANDIDATES)
    for path in candidates:
        if path and os.path.exists(path):
            try:
                return ImageFont.truetype(path, font_size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_ascii_to_image(
    ascii_art: str,
    font_size: int = 18,
    padding: int = 20,
    bg_color: Tuple[int, int, int] = (255, 255, 255),
    fg_color: Tuple[int, int, int] = (0, 0, 0),
    line_spacing: int = 4,
    font_path: Optional[str] = None,
    min_size: Tuple[int, int] = (128, 128),
    max_width_px: int = 1600,
    max_height_px: int = 1200,
) -> Image.Image:
    """Render an ASCII art string to a clean monochrome PIL Image."""
    text = ascii_art.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if not lines or all(not line.strip() for line in lines):
        lines = ["(empty)"]

    font = load_monospace_font(font_size=font_size, font_path=font_path)

    # Measure character cell size using a dummy canvas
    dummy_img = Image.new("RGB", (10, 10), bg_color)
    draw = ImageDraw.Draw(dummy_img)

    bbox = draw.textbbox((0, 0), "M", font=font)
    char_w = max(1, bbox[2] - bbox[0])
    char_h = max(1, bbox[3] - bbox[1])

    max_cols = max(len(line) for line in lines)
    num_rows = len(lines)

    width = max(min_size[0], max_cols * char_w + 2 * padding)
    height = max(min_size[1], num_rows * (char_h + line_spacing) + 2 * padding)

    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    y = padding
    for line in lines:
        draw.text((padding, y), line, fill=fg_color, font=font)
        y += char_h + line_spacing

    # Downscale gracefully if art is extraordinarily large
    if img.width > max_width_px or img.height > max_height_px:
        img.thumbnail((max_width_px, max_height_px), Image.Resampling.LANCZOS)

    return img


def image_to_png_bytes(img: Image.Image) -> bytes:
    """Serialize a PIL Image to PNG bytes."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_ascii_to_base64_png(ascii_art: str, **kwargs) -> str:
    """Render ASCII art directly to a base64-encoded PNG string."""
    img = render_ascii_to_image(ascii_art, **kwargs)
    return base64.b64encode(image_to_png_bytes(img)).decode("utf-8")


def save_ascii_image(ascii_art: str, output_path: str | Path, **kwargs) -> Path:
    """Render ASCII art and save it to disk as PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = render_ascii_to_image(ascii_art, **kwargs)
    img.save(out, format="PNG")
    return out
