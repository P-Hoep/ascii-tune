#!/usr/bin/env python3
"""Fast local Mac (MPS / CPU) inference for AsciiGridDiT (~50-150ms per drawing!).

Usage:
    python scripts/run_mac_ascii_grid.py --model-path runs/vast_ascii_grid_2d/final/model_ema.pt --prompt "a sitting cat facing left"
    python scripts/run_mac_ascii_grid.py --model-path runs/vast_ascii_grid_2d/final/model_ema.pt   # interactive REPL
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import CLIPTextModel, CLIPTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ascii_grid.model import AsciiGridConfig, AsciiGridDiT
from ascii_grid.vocab import decode_grid


def load_ascii_grid(model_path: str):
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = AsciiGridConfig(**ckpt["config"])
    model = AsciiGridDiT(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    clip_tok = CLIPTokenizer.from_pretrained(cfg.text_encoder_id)
    clip_txt = CLIPTextModel.from_pretrained(cfg.text_encoder_id).to(device).eval()
    return model, clip_tok, clip_txt, device


@torch.inference_mode()
def generate_ascii(
    prompt: str,
    model: AsciiGridDiT,
    clip_tok: CLIPTokenizer,
    clip_txt: CLIPTextModel,
    device: torch.device,
    steps: int = 20,
    guidance_scale: float = 4.0,
    temperature: float = 0.65,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    toks = clip_tok(
        [prompt], padding="max_length", truncation=True, max_length=32, return_tensors="pt"
    ).to(device)
    out = clip_txt(**toks)
    grid = model.sample(
        out.last_hidden_state,
        out.pooler_output,
        toks["attention_mask"].to(torch.bool),
        steps=steps,
        guidance_scale=guidance_scale,
        temperature=temperature,
    )[0]
    art = decode_grid(grid.cpu().tolist(), crop=True)
    ms = (time.perf_counter() - t0) * 1000.0
    return art, ms


def main() -> None:
    p = argparse.ArgumentParser(description="Local Mac inference for AsciiGridDiT")
    p.add_argument("--model-path", default="runs/vast_ascii_grid_2d/final/model_ema.pt")
    p.add_argument("--prompt", default=None)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--cfg", type=float, default=4.0, help="Classifier-Free Guidance scale")
    p.add_argument("--temperature", type=float, default=0.65)
    args = p.parse_args()

    print(f"Loading AsciiGridDiT from {args.model_path} ...")
    model, clip_tok, clip_txt, device = load_ascii_grid(args.model_path)
    print(f"Ready on {device}!")

    if args.prompt:
        art, ms = generate_ascii(
            args.prompt, model, clip_tok, clip_txt, device, args.steps, args.cfg, args.temperature
        )
        print(f"\n[{ms:.0f} ms] {args.prompt}\n")
        print(art)
        return

    print("Interactive AsciiGridDiT playground (type 'quit' to exit):")
    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt or prompt.lower() in {"quit", "exit", "q"}:
            break
        art, ms = generate_ascii(
            prompt, model, clip_tok, clip_txt, device, args.steps, args.cfg, args.temperature
        )
        print(f"\n[{ms:.0f} ms]")
        print(art)


if __name__ == "__main__":
    main()
