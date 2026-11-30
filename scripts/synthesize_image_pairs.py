#!/usr/bin/env python3
"""Reverse-pair synthesis: turn human-drawn ASCII art into pose-aligned real images.

Renders each ASCII art piece as a crisp white-on-black scribble conditioning map and
runs SD1.5 + ControlNet-Scribble (`lllyasviel/control_v11p_sd15_scribble`) to synthesize
a matching photograph / illustration / sketch with the exact same silhouette and layout.

Flipping the pair gives aligned `(real_image -> human_ascii_art)` training data for
fine-tuning `Qwen/Qwen3.5-2B` as a semantic line-art Image-to-ASCII model.

Fully resume-safe: skips already-generated sample IDs and flushes JSONL every sample.

Example:
    python scripts/synthesize_image_pairs.py \
        --seeds-jsonl data/train_seeds.jsonl \
        --output-dir data/synth_images \
        --output-jsonl data/synth_pairs.jsonl \
        --max-samples 2500
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image, ImageFilter, ImageOps
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sve_ascii.dataset import load_jsonl
from sve_ascii.render import render_ascii_to_image

STYLE_TEMPLATES = [
    "a clean studio photograph of {desc}, centered on a simple plain background, sharp focus, high quality",
    "a minimalist flat vector illustration of {desc}, clean shapes, white background, crisp lines",
    "a colorful digital illustration of {desc}, clear silhouette, simple background, high quality",
    "a clean ink and watercolor drawing of {desc}, centered, white paper background",
]

NEGATIVE_PROMPT = (
    "text, watermark, letters, signature, blurry, low quality, cluttered background, "
    "cropped, deformed, noisy, ascii characters, typography"
)


def render_scribble_condition(ascii_art: str, size: int = 512) -> Image.Image:
    """Render ASCII art as a white-on-black scribble map padded to square `size x size`."""
    # Render dark characters on white background, then invert -> white strokes on black
    raw_img = render_ascii_to_image(
        ascii_art,
        font_size=24,
        padding=32,
        bg_color=(255, 255, 255),
        fg_color=(0, 0, 0),
        min_size=(256, 256),
        max_width_px=1024,
        max_height_px=1024,
    )
    inv = ImageOps.invert(raw_img.convert("L"))
    # Slightly dilate thin ASCII strokes so ControlNet Scribble tracks contours cleanly
    inv = inv.filter(ImageFilter.MaxFilter(3))

    # Fit inside a square canvas with comfortable margin
    target_inner = int(size * 0.84)
    inv.thumbnail((target_inner, target_inner), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    x = (size - inv.width) // 2
    y = (size - inv.height) // 2
    canvas.paste(inv.convert("RGB"), (x, y))
    return canvas


def load_controlnet_pipeline(
    base_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
    controlnet_model: str = "lllyasviel/control_v11p_sd15_scribble",
):
    """Load ungated SD1.5 + ControlNet-Scribble with fast UniPC scheduler on GPU."""
    from diffusers import (
        ControlNetModel,
        StableDiffusionControlNetPipeline,
        UniPCMultistepScheduler,
    )

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    controlnet = ControlNetModel.from_pretrained(controlnet_model, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        base_model,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def synthesize_pairs(
    seeds: List[Dict],
    output_dir: Path,
    output_jsonl: Path,
    max_samples: Optional[int] = 2500,
    num_inference_steps: int = 16,
    guidance_scale: float = 7.5,
    controlnet_scale: float = 0.85,
    image_size: int = 512,
    seed: int = 42,
) -> List[Dict]:
    """Synthesize aligned (image_path -> ascii_art) pairs with full resume support."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    existing: List[Dict] = []
    done_ids = set()
    if output_jsonl.exists():
        for row in load_jsonl(output_jsonl):
            if Path(row["image_path"]).exists():
                existing.append(row)
                done_ids.add(row["id"])

    target_seeds = seeds[:max_samples] if max_samples is not None else seeds
    remaining = [s for s in target_seeds if s["id"] not in done_ids]
    print(
        f"Reverse-pair synthesis: {len(done_ids)} already done, "
        f"{len(remaining)} remaining (out of {len(target_seeds)})."
    )

    if not remaining:
        return existing

    pipe = load_controlnet_pipeline()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with output_jsonl.open("a", encoding="utf-8") as f:
        for idx, sample in enumerate(tqdm(remaining, desc="Synthesizing aligned images")):
            sid = sample["id"]
            desc = sample.get("description") or sample.get("category") or "object"
            style_tmpl = STYLE_TEMPLATES[idx % len(STYLE_TEMPLATES)]
            prompt = style_tmpl.format(desc=desc)

            cond_img = render_scribble_condition(sample["ascii_art"], size=image_size)
            gen = torch.Generator(device=device).manual_seed(seed + idx)

            out_img = pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                image=cond_img,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=controlnet_scale,
                generator=gen,
            ).images[0]

            img_path = output_dir / f"{sid}.png"
            out_img.save(img_path, format="PNG")

            rec = {
                "id": sid,
                "image_path": str(img_path),
                "ascii_art": sample["ascii_art"],
                "category": sample.get("category", ""),
                "description": desc,
                "synthesis_prompt": prompt,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            existing.append(rec)

    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return existing


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Synthesize aligned Image->ASCII training pairs via ControlNet Scribble.")
    p.add_argument("--seeds-jsonl", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("data/synth_images"))
    p.add_argument("--output-jsonl", type=Path, default=Path("data/synth_pairs.jsonl"))
    p.add_argument("--max-samples", type=int, default=2500)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--guidance-scale", type=float, default=7.5)
    p.add_argument("--controlnet-scale", type=float, default=0.85)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seeds = load_jsonl(args.seeds_jsonl)
    pairs = synthesize_pairs(
        seeds=seeds,
        output_dir=args.output_dir,
        output_jsonl=args.output_jsonl,
        max_samples=args.max_samples,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        controlnet_scale=args.controlnet_scale,
        image_size=args.image_size,
        seed=args.seed,
    )
    print(f"Total synthesized aligned pairs ready: {len(pairs)}")


if __name__ == "__main__":
    main()
