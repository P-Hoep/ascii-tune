#!/usr/bin/env python3
"""Automated SD-Turbo visual benchmark on Mac.

Modes:
- default: 4x4 grid comparing prompt styles (`sticker`, `icon`, `pixel`, `comic`)
- `--sweep-steps`: 3x4 grid comparing `steps = 1, 2, 3, 4` x `mode = contour, hybrid, fill`
  on the winning `icon` style so you can pick the exact optimal step count & mode!
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_mac_sd_ascii import generate_sd_ascii, load_sd_turbo
from sve_ascii.image_to_ascii import render_color_ascii_to_image


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark SD-Turbo styles, steps & modes for Color ASCII")
    p.add_argument("--sweep-steps", action="store_true", help="Sweep steps (1-4) x mode (contour/hybrid/fill) on winning 'icon' style")
    p.add_argument("--prompt", default="orange sitting cat", help="Prompt used in --sweep-steps mode")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--width", type=int, default=56)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mode", default="hybrid", choices=["contour", "hybrid", "fill"])
    p.add_argument("--out", default="sd_prompt_benchmark.png")
    args = p.parse_args()

    pipe, device = load_sd_turbo()
    cell_w, cell_h, pad = 460, 420, 16
    t0 = time.perf_counter()

    if args.sweep_steps:
        step_list = [1, 2, 3, 4]
        mode_list = ["contour", "hybrid", "fill"]
        sheet = Image.new(
            "RGB",
            (len(step_list) * (cell_w + pad) + pad, len(mode_list) * (cell_h + pad) + pad + 40),
            color=(18, 18, 22),
        )
        draw = ImageDraw.Draw(sheet)
        for r, mode in enumerate(mode_list):
            for c, steps in enumerate(step_list):
                _, color_grid, _, sd_ms, ascii_ms = generate_sd_ascii(
                    pipe, device, prompt=args.prompt, width=args.width, steps=steps,
                    seed=args.seed, mode=mode, color=True, style="icon",
                )
                tile = render_color_ascii_to_image(color_grid, font_size=12, padding=10, bg_color=(26, 26, 32))
                tile.thumbnail((cell_w - 10, cell_h - 36), Image.Resampling.BILINEAR)
                x = pad + c * (cell_w + pad)
                y = 40 + pad + r * (cell_h + pad)
                draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(65, 65, 75), width=1)
                draw.text((x + 8, y + 6), f"[mode={mode} steps={steps}] ({sd_ms:.0f}ms)", fill=(220, 220, 230))
                sheet.paste(tile, (x + (cell_w - tile.width) // 2, y + 28 + (cell_h - 34 - tile.height) // 2))
                print(f"Done mode={mode:7s} steps={steps} -> SD {sd_ms:.0f}ms | ASCII {ascii_ms:.1f}ms")
        draw.text((pad, 12), f"SD-Turbo Steps x Mode Sweep (style=icon, prompt={args.prompt!r}, w={args.width}, seed={args.seed})", fill=(255, 255, 255))
        sheet.save(args.out)
        print(f"\n[OK] Saved 3x4 steps x mode sweep in {time.perf_counter() - t0:.1f}s -> {Path(args.out).resolve()}")
        return

    styles = ["sticker", "icon", "pixel", "comic"]
    prompts = ["orange sitting cat", "red lobster", "sailboat on water", "cozy house with sun"]
    sheet = Image.new(
        "RGB",
        (len(styles) * (cell_w + pad) + pad, len(prompts) * (cell_h + pad) + pad + 40),
        color=(18, 18, 22),
    )
    draw = ImageDraw.Draw(sheet)

    for r, prompt in enumerate(prompts):
        for c, style in enumerate(styles):
            _, color_grid, _, sd_ms, ascii_ms = generate_sd_ascii(
                pipe, device, prompt=prompt, width=args.width, steps=args.steps,
                seed=args.seed, mode=args.mode, color=True, style=style,
            )
            tile = render_color_ascii_to_image(color_grid, font_size=12, padding=10, bg_color=(26, 26, 32))
            tile.thumbnail((cell_w - 10, cell_h - 36), Image.Resampling.BILINEAR)
            x = pad + c * (cell_w + pad)
            y = 40 + pad + r * (cell_h + pad)
            draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(65, 65, 75), width=1)
            draw.text((x + 8, y + 6), f"[{style}] {prompt} ({sd_ms:.0f}ms)", fill=(220, 220, 230))
            sheet.paste(tile, (x + (cell_w - tile.width) // 2, y + 28 + (cell_h - 34 - tile.height) // 2))
            print(f"Done [{style:7s}] {prompt:22s} -> SD {sd_ms:.0f}ms | ASCII {ascii_ms:.1f}ms")

    draw.text((pad, 12), f"SD-Turbo Prompt Style Benchmark (mode={args.mode}, steps={args.steps}, width={args.width}, seed={args.seed})", fill=(255, 255, 255))
    sheet.save(args.out)
    print(f"\n[OK] Saved 4x4 comparison sheet in {time.perf_counter() - t0:.1f}s -> {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
