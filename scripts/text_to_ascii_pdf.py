#!/usr/bin/env python3
"""Convert a text file into a pictographic ASCII-art PDF using local Qwen3-0.6B.

Each word in the input .txt file is rendered as a deterministic ASCII-art glyph
(temperature=0.0 by default, cached per unique word so repeated words are 100%
identical and fast) and typeset left-to-right onto multi-page PDF sheets.

Usage:
    python scripts/text_to_ascii_pdf.py --input story.txt --output story_ascii.pdf

    # Pure pictographic mode (hide word captions under each drawing)
    python scripts/text_to_ascii_pdf.py --input story.txt --output story_ascii.pdf --no-labels

    # Adjust grid density (words per line x lines per page)
    python scripts/text_to_ascii_pdf.py --input story.txt --output story_ascii.pdf --cols 6 --rows 7
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_mac_0_6b import DEFAULT_LOCAL_DIR, load_local_qwen3_0_6b, _apply_template
from sve_ascii.prompts import extract_art, format_generation_messages
from sve_ascii.render import load_monospace_font, render_ascii_to_image


_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


def parse_text_paragraphs(text: str) -> List[List[str]]:
    """Split text into paragraphs of words (preserving paragraph breaks)."""
    paragraphs: List[List[str]] = []
    for raw_para in re.split(r"\n\s*\n", text.strip()):
        words = _WORD_RE.findall(raw_para)
        if words:
            paragraphs.append(words)
    return paragraphs


@torch.inference_mode()
def generate_word_ascii(
    model,
    tokenizer,
    device: torch.device,
    word: str,
    temperature: float = 0.0,
    repetition_penalty: float = 1.1,
    max_new_tokens: int = 256,
) -> str:
    """Deterministically generate ASCII art for a single word (temperature=0.0 by default)."""
    prompt = f"Draw an ASCII art of {word}."
    text = _apply_template(tokenizer, format_generation_messages(prompt))
    inputs = tokenizer(text, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    do_sample = temperature > 0.0
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=0.8, top_k=20)
    if repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty

    out = model.generate(**inputs, **gen_kwargs)
    decoded = tokenizer.decode(out[0][input_len:], skip_special_tokens=True)
    art, _ = extract_art(decoded)
    return art or word


def build_word_tile(
    ascii_art: str,
    label: Optional[str],
    tile_size: Tuple[int, int],
    show_border: bool = False,
) -> Image.Image:
    """Render one word's ASCII art neatly centered inside a fixed-size tile."""
    tw, th = tile_size
    tile = Image.new("RGB", (tw, th), (255, 255, 255))
    draw = ImageDraw.Draw(tile)

    label_h = 24 if label else 0
    art_box_w = tw - 12
    art_box_h = th - label_h - 12

    art_img = render_ascii_to_image(ascii_art, font_size=16, padding=10, min_size=(64, 64))
    art_img.thumbnail((max(16, art_box_w), max(16, art_box_h)), Image.Resampling.LANCZOS)

    x = (tw - art_img.width) // 2
    y = 6 + (art_box_h - art_img.height) // 2
    tile.paste(art_img, (x, y))

    if label:
        font = load_monospace_font(font_size=13)
        bbox = draw.textbbox((0, 0), label, font=font)
        lw = bbox[2] - bbox[0]
        lx = max(4, (tw - lw) // 2)
        ly = th - label_h + 3
        draw.text((lx, ly), label, fill=(90, 90, 90), font=font)

    if show_border:
        draw.rectangle([0, 0, tw - 1, th - 1], outline=(230, 230, 230), width=1)

    return tile


def typeset_paragraphs_to_pdf(
    paragraphs: List[List[str]],
    word_to_art: Dict[str, str],
    output_pdf: Path,
    cols: int = 5,
    rows: int = 6,
    show_labels: bool = True,
    show_borders: bool = False,
    page_size: Tuple[int, int] = (1275, 1650),  # US Letter @ 150 DPI
    margin: int = 60,
    gap: int = 12,
) -> int:
    """Typeset word tiles left-to-right across multi-page PDF sheets."""
    pw, ph = page_size
    usable_w = pw - 2 * margin - (cols - 1) * gap
    usable_h = ph - 2 * margin - (rows - 1) * gap
    tile_w = usable_w // cols
    tile_h = usable_h // rows

    pages: List[Image.Image] = []
    cur_page = Image.new("RGB", (pw, ph), (255, 255, 255))
    col = 0
    row = 0

    def _new_page():
        nonlocal cur_page, col, row
        pages.append(cur_page)
        cur_page = Image.new("RGB", (pw, ph), (255, 255, 255))
        col = 0
        row = 0

    # Cache rendered PIL tiles per (word_lower, display_label)
    tile_cache: Dict[Tuple[str, Optional[str]], Image.Image] = {}

    for p_idx, words in enumerate(paragraphs):
        if p_idx > 0 and col > 0:
            # Start new paragraph on a fresh line
            col = 0
            row += 1
            if row >= rows:
                _new_page()

        for word in words:
            key = word.lower()
            label = word if show_labels else None
            cache_k = (key, label)
            if cache_k not in tile_cache:
                art = word_to_art.get(key, word)
                tile_cache[cache_k] = build_word_tile(
                    art, label=label, tile_size=(tile_w, tile_h), show_border=show_borders
                )

            x = margin + col * (tile_w + gap)
            y = margin + row * (tile_h + gap)
            cur_page.paste(tile_cache[cache_k], (x, y))

            col += 1
            if col >= cols:
                col = 0
                row += 1
                if row >= rows:
                    _new_page()

    # Append final page if anything was drawn on it (or if document was empty)
    if col > 0 or row > 0 or not pages:
        pages.append(cur_page)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(
        output_pdf,
        "PDF",
        resolution=150.0,
        save_all=True,
        append_images=pages[1:],
    )
    return len(pages)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Turn a text file into a static ASCII-art pictographic PDF using local Qwen3-0.6B."
    )
    p.add_argument("--input", type=Path, required=True, help="Path to input .txt file.")
    p.add_argument("--output", type=Path, default=Path("ascii_text.pdf"), help="Output PDF path.")
    p.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_LOCAL_DIR,
        help="Path to local Qwen3-0.6B checkpoint (default: models/qwen3-0.6b).",
    )
    p.add_argument(
        "--cache-json",
        type=Path,
        default=None,
        help="Optional JSON dictionary cache so words stay identical & fast across multiple runs.",
    )
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 = static/deterministic per word.")
    p.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.1,
        help="Mild deterministic guard against vertical-line loops at temp=0 (set 1.0 to disable).",
    )
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--cols", type=int, default=5, help="Words per line.")
    p.add_argument("--rows", type=int, default=6, help="Lines per page.")
    p.add_argument("--no-labels", action="store_true", help="Hide text word captions beneath each drawing.")
    p.add_argument("--borders", action="store_true", help="Draw faint grid borders around each word tile.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    text = args.input.read_text(encoding="utf-8")
    paragraphs = parse_text_paragraphs(text)
    all_words = [w for para in paragraphs for w in para]
    unique_words = list(dict.fromkeys(w.lower() for w in all_words))

    if not unique_words:
        raise ValueError(f"No words found in {args.input}")

    word_to_art: Dict[str, str] = {}
    if args.cache_json and args.cache_json.exists():
        word_to_art = json.loads(args.cache_json.read_text(encoding="utf-8"))
        print(f"Loaded {len(word_to_art)} cached words from {args.cache_json}")

    missing = [w for w in unique_words if w not in word_to_art]
    print(
        f"Input: {len(all_words)} total words ({len(unique_words)} unique, "
        f"{len(missing)} to generate at temp={args.temperature})"
    )

    if missing:
        model, tokenizer, device = load_local_qwen3_0_6b(args.model_dir)
        for word in tqdm(missing, desc="Generating word glyphs"):
            word_to_art[word] = generate_word_ascii(
                model,
                tokenizer,
                device,
                word,
                temperature=args.temperature,
                repetition_penalty=args.repetition_penalty,
                max_new_tokens=args.max_new_tokens,
            )
            if args.cache_json:
                args.cache_json.parent.mkdir(parents=True, exist_ok=True)
                args.cache_json.write_text(
                    json.dumps(word_to_art, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    num_pages = typeset_paragraphs_to_pdf(
        paragraphs=paragraphs,
        word_to_art=word_to_art,
        output_pdf=args.output,
        cols=args.cols,
        rows=args.rows,
        show_labels=not args.no_labels,
        show_borders=args.borders,
    )
    print(f"Saved {num_pages}-page ASCII-art PDF to: {args.output}")


if __name__ == "__main__":
    main()
