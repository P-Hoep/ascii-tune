#!/usr/bin/env python3
"""Fast local Mac (MPS / CPU) inference for AsciiGridDiT (~50-150ms per drawing!).

Examples:
    # Interactive playground (auto-finds local model or downloads from HF Hub)
    python scripts/run_mac_ascii_grid.py

    # Single prompt with custom CFG / steps / seed / PNG export
    python scripts/run_mac_ascii_grid.py --prompt "a sitting cat facing left" --cfg 4.5 --steps 24 --save-png cat.png

    # Generate 4 variations in parallel
    python scripts/run_mac_ascii_grid.py --prompt "a sailboat on the water" --num-samples 4

    # Load directly from Hugging Face Hub
    python scripts/run_mac_ascii_grid.py --hf-repo p-hoep/ascii-grid-dit-42m --prompt "a dragon"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from transformers import CLIPTextModel, CLIPTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ascii_grid.model import AsciiGridConfig, AsciiGridDiT
from ascii_grid.vocab import decode_grid


def resolve_checkpoint(model_path: Optional[str], hf_repo: str) -> Path:
    """Resolve a local .pt checkpoint or fall back to downloading model_ema.pt from HF Hub."""
    candidates = []
    if model_path:
        candidates.append(Path(model_path))
    candidates.extend(
        [
            REPO_ROOT / "runs" / "vast_ascii_grid_2d" / "final" / "model_ema.pt",
            REPO_ROOT / "runs" / "vast_ascii_grid_2d" / "checkpoints" / "best_ema.pt",
        ]
    )
    for p in candidates:
        if p.exists():
            return p

    print(f"No local checkpoint found; downloading model_ema.pt from Hugging Face ({hf_repo}) ...")
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=hf_repo, filename="model_ema.pt")
    return Path(downloaded)


def load_ascii_grid(model_path: Optional[str], hf_repo: str = "p-hoep/ascii-grid-dit-42m"):
    ckpt_path = resolve_checkpoint(model_path, hf_repo)
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = AsciiGridConfig(**ckpt["config"])
    model = AsciiGridDiT(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    clip_tok = CLIPTokenizer.from_pretrained(cfg.text_encoder_id)
    clip_txt = CLIPTextModel.from_pretrained(cfg.text_encoder_id).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[OK] Loaded {ckpt_path.name} ({n_params:.1f}M params, {cfg.height}x{cfg.width} grid) on {device}")
    return model, clip_tok, clip_txt, device


@torch.inference_mode()
def generate_ascii_batch(
    prompt: str,
    model: AsciiGridDiT,
    clip_tok: CLIPTokenizer,
    clip_txt: CLIPTextModel,
    device: torch.device,
    num_samples: int = 1,
    steps: int = 20,
    guidance_scale: float = 4.0,
    temperature: float = 0.65,
    seed: Optional[int] = None,
) -> Tuple[List[str], float]:
    if seed is not None:
        torch.manual_seed(seed)
    t0 = time.perf_counter()
    toks = clip_tok(
        [prompt] * num_samples,
        padding="max_length",
        truncation=True,
        max_length=32,
        return_tensors="pt",
    ).to(device)
    out = clip_txt(**toks)
    grids = model.sample(
        out.last_hidden_state,
        out.pooler_output,
        toks["attention_mask"].to(torch.bool),
        steps=steps,
        guidance_scale=guidance_scale,
        temperature=temperature,
    )
    arts = [decode_grid(g.cpu().tolist(), crop=True) for g in grids]
    ms = (time.perf_counter() - t0) * 1000.0
    return arts, ms


def main() -> None:
    p = argparse.ArgumentParser(description="Local Mac inference for AsciiGridDiT")
    p.add_argument("--model-path", default=None, help="Path to local model_ema.pt or best_ema.pt")
    p.add_argument("--hf-repo", default="p-hoep/ascii-grid-dit-42m", help="Fallback HF Hub repo")
    p.add_argument("--prompt", default=None, help="Prompt to generate (omit for interactive REPL)")
    p.add_argument("--num-samples", "-n", type=int, default=1, help="Number of variations to generate")
    p.add_argument("--steps", type=int, default=20, help="MaskGIT diffusion steps (12-32)")
    p.add_argument("--cfg", type=float, default=4.0, help="Classifier-Free Guidance scale (1.0-7.0)")
    p.add_argument("--temperature", type=float, default=0.65, help="Sampling temperature (0.1-1.0)")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    p.add_argument("--save-png", default=None, help="Optional path to save rendered PNG")
    args = p.parse_args()

    model, clip_tok, clip_txt, device = load_ascii_grid(args.model_path, args.hf_repo)

    if args.prompt:
        arts, ms = generate_ascii_batch(
            args.prompt,
            model,
            clip_tok,
            clip_txt,
            device,
            num_samples=args.num_samples,
            steps=args.steps,
            guidance_scale=args.cfg,
            temperature=args.temperature,
            seed=args.seed,
        )
        print(f"\n[{ms:.0f} ms for {len(arts)} sample(s) | steps={args.steps} cfg={args.cfg} temp={args.temperature}] {args.prompt}")
        for idx, art in enumerate(arts, 1):
            if len(arts) > 1:
                print(f"\n--- Sample {idx}/{len(arts)} ---")
            print(art)
        if args.save_png:
            from sve_ascii.render import render_ascii_to_image

            img = render_ascii_to_image(arts[0] or "(empty)", font_size=16, padding=14)
            img.save(args.save_png)
            print(f"\n[OK] Saved PNG to {args.save_png}")
        return

    steps, cfg, temp, num_samples, seed = args.steps, args.cfg, args.temperature, args.num_samples, args.seed
    print("\nInteractive AsciiGridDiT playground")
    print("Commands: /cfg <val>  /steps <int>  /temp <val>  /n <int>  /seed <int|none>  quit")
    while True:
        try:
            raw = input(f"\n[steps={steps} cfg={cfg} temp={temp} n={num_samples}] Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not raw or raw.lower() in {"quit", "exit", "q"}:
            break
        if raw.startswith("/"):
            parts = raw.split()
            cmd = parts[0].lower()
            try:
                if cmd == "/cfg":
                    cfg = float(parts[1])
                elif cmd == "/steps":
                    steps = int(parts[1])
                elif cmd == "/temp":
                    temp = float(parts[1])
                elif cmd == "/n":
                    num_samples = max(1, int(parts[1]))
                elif cmd == "/seed":
                    seed = None if parts[1].lower() == "none" else int(parts[1])
                else:
                    print("Unknown command. Use /cfg, /steps, /temp, /n, /seed")
            except Exception:
                print("Invalid value.")
            continue

        arts, ms = generate_ascii_batch(
            raw, model, clip_tok, clip_txt, device,
            num_samples=num_samples, steps=steps, guidance_scale=cfg, temperature=temp, seed=seed,
        )
        print(f"\n[{ms:.0f} ms]")
        for idx, art in enumerate(arts, 1):
            if len(arts) > 1:
                print(f"\n--- Sample {idx}/{len(arts)} ---")
            print(art)


if __name__ == "__main__":
    main()
