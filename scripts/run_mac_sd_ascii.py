#!/usr/bin/env python3
"""Instant Text -> SD-Turbo B&W Line Art -> Orientation-Aware 2D ASCII on Mac!

Bolts a fast 6-region shape-vector + edge-orientation ASCII head onto `stabilityai/sd-turbo`
(2-4 steps, ~1-2s on Apple Silicon MPS, ~3-5s on CPU). Zero training required!

Examples:
    # Interactive playground:
    python scripts/run_mac_sd_ascii.py

    # Single prompt:
    python scripts/run_mac_sd_ascii.py --prompt "a sitting cat facing left" --width 56

    # Save both the generated B&W sketch and rendered ASCII PNG:
    python scripts/run_mac_sd_ascii.py --prompt "a dragon" --save-sketch dragon_sketch.png --save-png dragon_ascii.png

    # Convert any existing local image to crisp ASCII (skips loading SD-Turbo!):
    python scripts/run_mac_sd_ascii.py --image my_drawing.png --width 60
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sve_ascii.image_to_ascii import image_to_ascii

LINE_ART_TEMPLATE = (
    "{prompt}, minimalist black ink line art drawing on pure white background, "
    "clean bold dark outlines, simple iconic silhouette, no shading, no gray background, coloring book style"
)


def load_sd_turbo(model_id: str = "stabilityai/sd-turbo", force_cpu: bool = False):
    import torch
    from diffusers import AutoPipelineForText2Image

    if not force_cpu and torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    elif not force_cpu and torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    print(f"Loading {model_id} on {device} ({dtype}) ...")
    pipe = AutoPipelineForText2Image.from_pretrained(
        model_id,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
    )
    pipe = pipe.to(device)
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    print(f"[OK] Ready on {device}!")
    return pipe, device


def generate_sd_ascii(
    pipe,
    device: str,
    prompt: str,
    width: int = 56,
    steps: int = 3,
    seed: Optional[int] = None,
    crisp_palette: bool = True,
) -> tuple[str, Image.Image, float, float]:
    import torch

    full_prompt = LINE_ART_TEMPLATE.format(prompt=prompt)
    gen = None
    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(seed)

    t0 = time.perf_counter()
    sketch = pipe(
        prompt=full_prompt,
        num_inference_steps=steps,
        guidance_scale=0.0,
        height=512,
        width=512,
        generator=gen,
    ).images[0]
    sd_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    art = image_to_ascii(sketch, width=width, crisp_palette=crisp_palette)
    ascii_ms = (time.perf_counter() - t1) * 1000.0
    return art, sketch, sd_ms, ascii_ms


def main() -> None:
    p = argparse.ArgumentParser(description="SD-Turbo -> Shape-Vector 2D ASCII on Mac")
    p.add_argument("--model-id", default="stabilityai/sd-turbo")
    p.add_argument("--prompt", default=None, help="Prompt to draw (omit for interactive REPL)")
    p.add_argument("--image", default=None, help="Convert an existing local image directly (no SD load)")
    p.add_argument("--width", type=int, default=56, help="Target ASCII width in columns")
    p.add_argument("--steps", type=int, default=3, help="SD-Turbo steps (1-4; 2-3 is the sweet spot)")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    p.add_argument("--full-palette", action="store_true", help="Use full alphanumeric density palette instead of crisp stroke palette")
    p.add_argument("--cpu", action="store_true", help="Force CPU mode")
    p.add_argument("--save-sketch", default=None, help="Optional path to save raw SD-Turbo B&W sketch PNG")
    p.add_argument("--save-png", default=None, help="Optional path to save rendered ASCII PNG")
    args = p.parse_args()

    crisp = not args.full_palette

    if args.image:
        img = Image.open(args.image)
        t0 = time.perf_counter()
        art = image_to_ascii(img, width=args.width, crisp_palette=crisp)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"[{ms:.1f} ms] {args.image}\n")
        print(art)
        if args.save_png:
            from sve_ascii.render import render_ascii_to_image

            render_ascii_to_image(art or "(empty)", font_size=15, padding=12).save(args.save_png)
            print(f"\n[OK] Saved ASCII PNG to {args.save_png}")
        return

    pipe, device = load_sd_turbo(args.model_id, force_cpu=args.cpu)

    if args.prompt:
        art, sketch, sd_ms, ascii_ms = generate_sd_ascii(
            pipe, device, args.prompt, width=args.width, steps=args.steps, seed=args.seed, crisp_palette=crisp
        )
        print(f"\n[SD-Turbo: {sd_ms:.0f} ms | ASCII Head: {ascii_ms:.1f} ms] {args.prompt}\n")
        print(art)
        if args.save_sketch:
            sketch.save(args.save_sketch)
            print(f"\n[OK] Saved sketch to {args.save_sketch}")
        if args.save_png:
            from sve_ascii.render import render_ascii_to_image

            render_ascii_to_image(art or "(empty)", font_size=15, padding=12).save(args.save_png)
            print(f"[OK] Saved ASCII PNG to {args.save_png}")
        return

    width, steps, seed = args.width, args.steps, args.seed
    print("\nInteractive SD-Turbo -> ASCII Playground")
    print("Commands: /width <int>  /steps <1-4>  /seed <int|none>  /palette crisp|full  quit")
    while True:
        try:
            raw = input(f"\n[w={width} steps={steps} seed={seed}] Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not raw or raw.lower() in {"quit", "exit", "q"}:
            break
        if raw.startswith("/"):
            parts = raw.split()
            cmd = parts[0].lower()
            try:
                if cmd == "/width":
                    width = max(20, int(parts[1]))
                elif cmd == "/steps":
                    steps = max(1, min(8, int(parts[1])))
                elif cmd == "/seed":
                    seed = None if parts[1].lower() == "none" else int(parts[1])
                elif cmd == "/palette":
                    crisp = parts[1].lower() != "full"
                else:
                    print("Unknown command.")
            except Exception:
                print("Invalid value.")
            continue

        art, _, sd_ms, ascii_ms = generate_sd_ascii(
            pipe, device, raw, width=width, steps=steps, seed=seed, crisp_palette=crisp
        )
        print(f"\n[SD-Turbo: {sd_ms:.0f} ms | ASCII Head: {ascii_ms:.1f} ms]\n")
        print(art)


if __name__ == "__main__":
    main()
