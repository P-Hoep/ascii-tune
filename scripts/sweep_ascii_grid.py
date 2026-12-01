#!/usr/bin/env python3
"""Wide sampling hyperparameter survey for AsciiGridDiT (saves results to a text file).

Tests combinations of:
- Prompt phrasing (1-word vs. training-style rich description)
- Classifier-Free Guidance (`cfg`)
- Sampling `temperature`
- MaskGIT `steps`
- `space_bias` (negative bias on space token during early steps so outlines lock in before empty space)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ascii_grid.model import AsciiGridDiT
from ascii_grid.vocab import MASK_TOKEN_ID, SPACE_TOKEN_ID, decode_grid
from scripts.run_mac_ascii_grid import load_ascii_grid


@torch.inference_mode()
def sample_with_space_bias(
    model: AsciiGridDiT,
    text_seq: torch.Tensor,
    text_pool: torch.Tensor,
    text_mask: torch.Tensor,
    steps: int = 24,
    guidance_scale: float = 2.0,
    temperature: float = 0.8,
    space_penalty: float = 0.0,
    seed: int = 42,
) -> str:
    torch.manual_seed(seed)
    B = 1
    H, W = model.cfg.height, model.cfg.width
    N = H * W
    device = text_pool.device

    grid = torch.full((B, H, W), MASK_TOKEN_ID, dtype=torch.long, device=device)
    null_pool = model.null_text_pool.expand(B, -1).to(text_pool.dtype)
    null_seq = model.null_text_seq.expand(B, text_seq.shape[1], -1).to(text_seq.dtype)
    null_mask = torch.ones_like(text_mask)

    for step in range(steps):
        frac = step / steps
        t_cur = torch.full((B,), math.cos(frac * math.pi * 0.5), device=device)

        logits_cond = model.forward(grid, t_cur, text_seq, text_pool, text_mask)
        if guidance_scale > 1.0:
            logits_uncond = model.forward(grid, t_cur, null_seq, null_pool, null_mask)
            logits = logits_uncond + guidance_scale * (logits_cond - logits_uncond)
        else:
            logits = logits_cond

        logits[..., MASK_TOKEN_ID] = -1e9
        if space_penalty > 0.0 and frac < 0.7:
            # Discourage premature space lock-in on early steps
            logits[..., SPACE_TOKEN_ID] -= space_penalty * (1.0 - frac)

        cur_temp = max(0.05, temperature * (1.0 - frac))
        probs = F.softmax(logits / cur_temp, dim=-1)
        sampled = torch.multinomial(probs.view(B * N, model.cfg.vocab_size), num_samples=1).view(B, H, W)
        conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

        is_masked = grid == MASK_TOKEN_ID
        sampled = torch.where(is_masked, sampled, grid)
        conf = torch.where(is_masked, conf, torch.full_like(conf, 1e9))

        if step == steps - 1:
            grid = sampled
            break

        next_ratio = math.cos(((step + 1) / steps) * math.pi * 0.5)
        n_mask_next = int(round(next_ratio * N))
        if n_mask_next <= 0:
            grid = sampled
            break

        noise = -torch.log(-torch.log(torch.rand_like(conf).clamp(min=1e-6)))
        noisy_conf = conf + (cur_temp * 0.5) * noise * is_masked.float()
        _, low_idx = torch.topk(noisy_conf.view(B, N), k=n_mask_next, dim=-1, largest=False)
        next_mask = torch.zeros((B, N), dtype=torch.bool, device=device)
        next_mask.scatter_(1, low_idx, True)
        grid = torch.where(next_mask.view(B, H, W), torch.full_like(sampled, MASK_TOKEN_ID), sampled)

    return decode_grid(grid[0].cpu().tolist(), crop=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Wide sampling sweep for AsciiGridDiT")
    p.add_argument("--model-path", default="runs/vast_ascii_grid_2d/final/model_ema.pt")
    p.add_argument("--out", default="ascii_grid_sweep.txt")
    args = p.parse_args()

    model, clip_tok, clip_txt, device = load_ascii_grid(args.model_path)

    # Curated wide sweep of (prompt, cfg, temp, steps, space_penalty, seed)
    configs = [
        # 1. Compare 1-word vs rich training-style description
        ("cat", 1.5, 0.8, 24, 0.0, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 1.0, 0.8, 24, 0.0, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 1.5, 0.8, 24, 0.0, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 2.0, 0.8, 24, 0.0, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 3.0, 0.8, 24, 0.0, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 5.0, 0.8, 24, 0.0, 42),
        # 2. Temperature sweep at cfg=2.0
        ("a cute sitting cat facing forward with pointy ears and whiskers", 2.0, 0.3, 24, 0.0, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 2.0, 0.6, 24, 0.0, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 2.0, 1.1, 24, 0.0, 42),
        # 3. Steps sweep
        ("a cute sitting cat facing forward with pointy ears and whiskers", 2.0, 0.8, 12, 0.0, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 2.0, 0.8, 48, 0.0, 42),
        # 4. Space-penalty sweep (prevents empty-space lock-in!)
        ("a cute sitting cat facing forward with pointy ears and whiskers", 2.0, 0.8, 24, 0.5, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 2.5, 0.8, 24, 1.0, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 3.5, 0.8, 24, 1.5, 42),
        ("a cute sitting cat facing forward with pointy ears and whiskers", 2.5, 0.6, 32, 0.8, 7),
        # 5. Other classic concepts at promising settings
        ("a cozy small house with a pitched roof, chimney, and door", 2.0, 0.7, 24, 0.5, 42),
        ("a small sailboat floating on calm water", 2.0, 0.7, 24, 0.5, 42),
        ("a smiling human face with two eyes and a mouth", 2.0, 0.7, 24, 0.5, 42),
    ]

    # Cache CLIP embeddings per unique prompt
    prompt_cache = {}
    for prompt in {c[0] for c in configs}:
        toks = clip_tok([prompt], padding="max_length", truncation=True, max_length=32, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = clip_txt(**toks)
        prompt_cache[prompt] = (out.last_hidden_state, out.pooler_output, toks["attention_mask"].to(torch.bool))

    lines = [f"AsciiGridDiT Wide Sampling Survey ({len(configs)} runs)\n" + "=" * 72 + "\n"]
    t_all = time.perf_counter()

    for idx, (prompt, cfg, temp, steps, sp, seed) in enumerate(configs, 1):
        seq, pool, mask = prompt_cache[prompt]
        t0 = time.perf_counter()
        art = sample_with_space_bias(model, seq, pool, mask, steps=steps, guidance_scale=cfg, temperature=temp, space_penalty=sp, seed=seed)
        ms = (time.perf_counter() - t0) * 1000.0
        header = (
            f"[{idx:02d}/{len(configs)}] prompt={prompt!r}\n"
            f"     cfg={cfg} | temp={temp} | steps={steps} | space_penalty={sp} | seed={seed} | {ms:.0f}ms\n"
            + "-" * 72
        )
        print(f"Running {idx:02d}/{len(configs)}: cfg={cfg} temp={temp} steps={steps} sp={sp} ({ms:.0f}ms)")
        lines.append(header + "\n" + (art if art.strip() else "(empty)") + "\n\n")

    out_path = Path(args.out)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[OK] Saved full survey ({time.perf_counter() - t_all:.1f}s) to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
