#!/usr/bin/env python3
"""Instant Text -> SD-Turbo -> Orientation-Aware 2D ASCII (B&W or 24-bit Truecolor!) on Mac.

Examples:
    # Interactive playground:
    python scripts/run_mac_sd_ascii.py

    # Full 24-bit Truecolor ANSI ASCII + colored PNG export:
    python scripts/run_mac_sd_ascii.py --prompt "red lobster" --color --mode fill --save-png lobster_color.png --save-ansi lobster.ans

    # Crisp hollow B&W line art:
    python scripts/run_mac_sd_ascii.py --prompt "a sitting cat facing left" --width 56 --seed 42

    # Convert any existing local image in full color:
    python scripts/run_mac_sd_ascii.py --image photo.png --color --mode fill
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

from sve_ascii.image_to_ascii import (
    image_to_ascii,
    image_to_color_ascii,
    render_color_ascii_to_image,
)

LINE_ART_TEMPLATE = (
    "simple hollow black outline drawing of {prompt}, thin single black line contour only, "
    "completely white empty interior, pure white background, minimalist vector icon, "
    "clean geometric curves, no solid black fill, no shading, no hatching, no texture, centered"
)

COLOR_ART_TEMPLATE = (
    "simple vibrant flat-color vector illustration of {prompt}, bold clean outlines, "
    "bright solid colors, isolated on pure white background, minimalist icon style, centered"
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
        dtype=dtype,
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
    mode: str = "contour",
    color: bool = False,
    crisp_palette: bool = True,
):
    import torch

    tmpl = COLOR_ART_TEMPLATE if color else LINE_ART_TEMPLATE
    full_prompt = tmpl.format(prompt=prompt)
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
    color_grid = None
    if color:
        art, color_grid = image_to_color_ascii(
            sketch, width=width, crisp_palette=crisp_palette, mode=mode
        )
    else:
        art = image_to_ascii(sketch, width=width, crisp_palette=crisp_palette, mode=mode)
    ascii_ms = (time.perf_counter() - t1) * 1000.0
    return art, color_grid, sketch, sd_ms, ascii_ms


def main() -> None:
    p = argparse.ArgumentParser(description="SD-Turbo -> 2D ASCII (B&W or 24-bit Color) on Mac")
    p.add_argument("--model-id", default="stabilityai/sd-turbo")
    p.add_argument("--prompt", default=None, help="Prompt to draw (omit for interactive REPL)")
    p.add_argument("--image", default=None, help="Convert an existing local image directly (no SD load)")
    p.add_argument("--width", type=int, default=56, help="Target ASCII width in columns")
    p.add_argument("--steps", type=int, default=3, help="SD-Turbo steps (1-4; 2-3 is the sweet spot)")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    p.add_argument("--mode", default=None, choices=["contour", "hybrid", "fill"], help="'contour' (hollow B&W default), 'hybrid' (color default: crisp outlines + smooth shade), or 'fill'")
    p.add_argument("--color", action="store_true", help="Preserve 24-bit Truecolor RGB in terminal & PNG")
    p.add_argument("--full-palette", action="store_true", help="Use full density palette in fill mode")
    p.add_argument("--cpu", action="store_true", help="Force CPU mode")
    p.add_argument("--save-sketch", default=None, help="Optional path to save raw SD-Turbo PNG")
    p.add_argument("--save-png", default=None, help="Optional path to save rendered ASCII PNG")
    p.add_argument("--save-ansi", default=None, help="Optional path to save ASCII/ANSI text file")
    args = p.parse_args()

    crisp = not args.full_palette
    mode = args.mode or ("hybrid" if args.color else "contour")

    if args.image:
        img = Image.open(args.image)
        t0 = time.perf_counter()
        color_grid = None
        if args.color:
            art, color_grid = image_to_color_ascii(img, width=args.width, crisp_palette=crisp, mode=mode)
        else:
            art = image_to_ascii(img, width=args.width, crisp_palette=crisp, mode=mode)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"[{ms:.1f} ms | mode={mode} | color={args.color}] {args.image}\n")
        print(art)
        if args.save_ansi:
            Path(args.save_ansi).write_text(art + "\n", encoding="utf-8")
            print(f"\n[OK] Saved ANSI text to {args.save_ansi}")
        if args.save_png:
            if args.color and color_grid is not None:
                render_color_ascii_to_image(color_grid, font_size=15, padding=12).save(args.save_png)
            else:
                from sve_ascii.render import render_ascii_to_image

                render_ascii_to_image(art or "(empty)", font_size=15, padding=12).save(args.save_png)
            print(f"[OK] Saved ASCII PNG to {args.save_png}")
        return

    pipe, device = load_sd_turbo(args.model_id, force_cpu=args.cpu)

    if args.prompt:
        art, color_grid, sketch, sd_ms, ascii_ms = generate_sd_ascii(
            pipe, device, args.prompt, width=args.width, steps=args.steps,
            seed=args.seed, mode=mode, color=args.color, crisp_palette=crisp,
        )
        print(f"\n[SD-Turbo: {sd_ms:.0f} ms | ASCII ({mode}, color={args.color}): {ascii_ms:.1f} ms] {args.prompt}\n")
        print(art)
        if args.save_sketch:
            sketch.save(args.save_sketch)
            print(f"\n[OK] Saved sketch to {args.save_sketch}")
        if args.save_ansi:
            Path(args.save_ansi).write_text(art + "\n", encoding="utf-8")
            print(f"[OK] Saved ANSI text to {args.save_ansi}")
        if args.save_png:
            if args.color and color_grid is not None:
                render_color_ascii_to_image(color_grid, font_size=15, padding=12).save(args.save_png)
            else:
                from sve_ascii.render import render_ascii_to_image

                render_ascii_to_image(art or "(empty)", font_size=15, padding=12).save(args.save_png)
            print(f"[OK] Saved ASCII PNG to {args.save_png}")
        return

    width, steps, seed, color = args.width, args.steps, args.seed, args.color
    print("\nInteractive SD-Turbo -> ASCII Playground")
    print("Commands: /color on|off  /mode contour|hybrid|fill  /width <int>  /steps <1-4>  /seed <int|none>  quit")
    while True:
        try:
            raw = input(f"\n[color={'on' if color else 'off'} mode={mode} w={width} steps={steps}] Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not raw or raw.lower() in {"quit", "exit", "q"}:
            break
        if raw.startswith("/"):
            parts = raw.split()
            cmd = parts[0].lower()
            try:
                if cmd == "/color" and parts[1].lower() in {"on", "off"}:
                    color = parts[1].lower() == "on"
                elif cmd == "/mode" and parts[1].lower() in {"contour", "hybrid", "fill"}:
                    mode = parts[1].lower()
                elif cmd == "/width":
                    width = max(20, int(parts[1]))
                elif cmd == "/steps":
                    steps = max(1, min(8, int(parts[1])))
                elif cmd == "/seed":
                    seed = None if parts[1].lower() == "none" else int(parts[1])
                else:
                    print("Unknown command. Use /color on|off, /mode contour|hybrid|fill, /width, /steps, /seed")
            except Exception:
                print("Invalid value.")
            continue

        art, _, _, sd_ms, ascii_ms = generate_sd_ascii(
            pipe, device, raw, width=width, steps=steps, seed=seed, mode=mode, color=color, crisp_palette=crisp
        )
        print(f"\n[SD-Turbo: {sd_ms:.0f} ms | ASCII ({mode}, color={color}): {ascii_ms:.1f} ms]\n")
        print(art)


if __name__ == "__main__":
    main()
