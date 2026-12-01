#!/usr/bin/env python3
"""Train AsciiGridDiT (~42M 2D Character-Grid Masked Diffusion Transformer) on Vast.ai.

- Frozen pretrained CLIP text tower (`openai/clip-vit-base-patch32`) gives full visual
  world knowledge of concepts & spatial attributes for free.
- Custom 2D Character-Grid DiT (exact 32x64 grid, 96 ASCII tokens, 2D axial pos emb,
  2D Conv stem + 2D Depthwise ConvFFN, AdaLN-Zero, CLIP cross-attention, EMA weights).
- Trains in ~15-20 min on an RTX 5090 (~$0.15-$0.20 total!).
- Token-driven auto-enable (no extra booleans):
    * WANDB_API_KEY present -> live W&B loss + epoch-by-epoch rendered ASCII galleries
    * HF_TOKEN present      -> auto-uploads model_ema.pt, config.json & galleries to HF Hub
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


SHOWCASE_PROMPTS = [
    "a sitting cat facing left",
    "a friendly dog facing right",
    "a sailboat on the water",
    "a butterfly with detailed wings",
    "a cozy house with a chimney",
    "an acoustic guitar",
    "a dragon",
    "a steaming coffee mug",
    "a rocket ship launching",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AsciiGridDiT 2D Character-Grid model")
    p.add_argument("--hf-dataset", default="p-hoep/ascii-art-sve-10k")
    p.add_argument("--hf-output-repo", default="p-hoep/ascii-grid-dit-42m")
    p.add_argument("--text-encoder", default="openai/clip-vit-base-patch32")
    p.add_argument("--height", type=int, default=32)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=0, help="0 = auto-select by VRAM")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ink-weight", type=float, default=4.0)
    p.add_argument("--min-quality", type=int, default=3)
    p.add_argument("--sample-every", type=int, default=10)
    p.add_argument("--work-dir", default="/workspace/ascii_grid_run")
    p.add_argument("--wandb-project", default="sve-ascii-grid-2d")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.inference_mode() if "torch" in sys.modules else (lambda f: f)
def _encode_prompts_clip(prompts: List[str], tokenizer, text_model, device, batch_size: int = 256):
    import torch

    all_seq = []
    all_pool = []
    all_mask = []
    text_model.eval()
    with torch.inference_mode():
        for i in range(0, len(prompts), batch_size):
            batch_txt = prompts[i : i + batch_size]
            toks = tokenizer(
                batch_txt,
                padding="max_length",
                truncation=True,
                max_length=32,
                return_tensors="pt",
            ).to(device)
            out = text_model(**toks)
            all_seq.append(out.last_hidden_state.to(torch.float16).cpu())
            all_pool.append(out.pooler_output.to(torch.float16).cpu())
            all_mask.append(toks["attention_mask"].to(torch.bool).cpu())
    return torch.cat(all_seq, dim=0), torch.cat(all_pool, dim=0), torch.cat(all_mask, dim=0)


def _render_showcase(
    model,
    prompts: List[str],
    tokenizer,
    text_model,
    device,
    out_png: Path,
    title_prefix: str = "",
    steps: int = 20,
    guidance_scale: float = 3.5,
):
    import matplotlib.pyplot as plt
    import torch

    from ascii_grid.vocab import decode_grid
    from sve_ascii.render import render_ascii_to_image

    seq, pool, mask = _encode_prompts_clip(prompts, tokenizer, text_model, device, batch_size=32)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast(device_type="cuda", dtype=dtype):
        grids = model.sample(
            seq.to(device=device, dtype=dtype),
            pool.to(device=device, dtype=dtype),
            mask.to(device=device),
            steps=steps,
            guidance_scale=guidance_scale,
            temperature=0.65,
        )

    arts = [decode_grid(g.cpu().tolist(), crop=True) for g in grids]
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    rows = []
    for ax, prompt, art in zip(axes.flat, prompts, arts):
        img = render_ascii_to_image(art or "(empty)", font_size=13, padding=10)
        rows.append((prompt, img, art))
        ax.imshow(img)
        ax.set_title(f"{title_prefix}{prompt}", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return rows


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir).resolve()
    eval_dir = work_dir / "eval_results"
    ckpt_dir = work_dir / "checkpoints"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import torch
    from datasets import load_dataset
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import CLIPTextModel, CLIPTokenizer

    from ascii_grid.model import AsciiGridConfig, AsciiGridDiT
    from ascii_grid.vocab import encode_ascii_to_grid

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected on this machine.")

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    if args.batch_size > 0:
        batch_size = args.batch_size
    elif vram_gb >= 70:
        batch_size = 32
    elif vram_gb >= 44:
        batch_size = 24
    elif vram_gb >= 20:
        batch_size = 16
    else:
        batch_size = 8

    # Token-driven feature flags
    wandb_key = os.environ.get("WANDB_API_KEY", "").strip()
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    wandb_enabled = bool(wandb_key)
    push_to_hf = bool(hf_token)

    print(f"[GPU] {gpu_name} ({vram_gb} GB) | batch_size={batch_size} | epochs={args.epochs}")
    print(f"[FEATURE] W&B Logging   : {'ON' if wandb_enabled else 'OFF'}")
    print(f"[FEATURE] HF Hub Backup : {'ON (' + args.hf_output_repo + ')' if push_to_hf else 'OFF'}")

    hf_api = None
    if push_to_hf:
        from huggingface_hub import HfApi, login

        login(token=hf_token, add_to_git_credential=False)
        hf_api = HfApi(token=hf_token)
        hf_api.create_repo(repo_id=args.hf_output_repo, repo_type="model", exist_ok=True)

    cfg = AsciiGridConfig(
        height=args.height,
        width=args.width,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        text_encoder_id=args.text_encoder,
    )

    model = AsciiGridDiT(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] AsciiGridDiT initialized: {n_params / 1e6:.2f}M parameters (grid {cfg.height}x{cfg.width})")

    run_name = f"ascii-grid-dit-{n_params/1e6:.0f}m-{cfg.height}x{cfg.width}-e{args.epochs}"
    run_meta = {
        **cfg.to_dict(),
        "params_m": round(n_params / 1e6, 2),
        "hf_dataset": args.hf_dataset,
        "hf_output_repo": args.hf_output_repo,
        "epochs": args.epochs,
        "batch_size": batch_size,
        "lr": args.lr,
        "ink_weight": args.ink_weight,
        "min_quality": args.min_quality,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
    }
    (work_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    (work_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    wandb_run = None
    if wandb_enabled:
        import wandb

        wandb.login(key=wandb_key, relogin=True)
        run_id = uuid.uuid4().hex[:12]
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=run_name,
            id=run_id,
            tags=["ascii-grid-dit", "2d-diffusion", "vast.ai", gpu_name.lower().replace(" ", "-")],
            config=run_meta,
        )
        print(f"[OK] W&B run active: {wandb_run.url}")

    # 1. Load & encode dataset onto exact 2D grids
    print(f"\n[1/4] Loading {args.hf_dataset} ...")
    hf_ds = load_dataset(args.hf_dataset, token=hf_token or None)

    def _extract_split(split_rows, min_q: int) -> Tuple[torch.Tensor, List[str]]:
        grids = []
        prompts = []
        for r in split_rows:
            q = r.get("quality_score")
            if q is not None and int(q) < min_q:
                continue
            art = r.get("ascii_art") or ""
            if not art.strip():
                continue
            desc = str(r.get("description") or r.get("category") or "ascii art").strip().rstrip(".")
            grids.append(encode_ascii_to_grid(art, height=cfg.height, width=cfg.width, center=True))
            prompts.append(desc)
        return torch.tensor(grids, dtype=torch.uint8), prompts

    train_grids, train_prompts = _extract_split(hf_ds["train"], args.min_quality)
    val_rows = list(hf_ds["eval_gen_generalization"]) + list(hf_ds["eval_und_seen"])
    val_grids, val_prompts = _extract_split(val_rows, 1)
    print(f"  Train grids: {tuple(train_grids.shape)} | Val grids: {tuple(val_grids.shape)}")

    # 2. Precompute frozen CLIP text embeddings once (~5 sec!)
    print(f"\n[2/4] Encoding {len(train_prompts)} prompts with frozen {args.text_encoder} ...")
    clip_tok = CLIPTokenizer.from_pretrained(args.text_encoder)
    clip_txt = CLIPTextModel.from_pretrained(args.text_encoder).to(device).eval()
    for p in clip_txt.parameters():
        p.requires_grad_(False)

    tr_seq, tr_pool, tr_mask = _encode_prompts_clip(train_prompts, clip_tok, clip_txt, device)
    va_seq, va_pool, va_mask = _encode_prompts_clip(val_prompts, clip_tok, clip_txt, device)
    print(f"  CLIP cache ready: seq={tuple(tr_seq.shape)}, pool={tuple(tr_pool.shape)}")

    train_loader = DataLoader(
        TensorDataset(train_grids, tr_seq, tr_pool, tr_mask),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_grids, va_seq, va_pool, va_mask),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # 3. Train AsciiGridDiT with AdamW + Cosine LR + EMA
    print(f"\n[3/4] Training AsciiGridDiT for {args.epochs} epochs ({len(train_loader)} steps/epoch) ...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(100, int(total_steps * 0.05))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    ema_decay = 0.999

    t0 = time.time()
    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for grids_b, seq_b, pool_b, mask_b in train_loader:
            grids_b = grids_b.to(device, dtype=torch.long, non_blocking=True)
            seq_b = seq_b.to(device, dtype=amp_dtype, non_blocking=True)
            pool_b = pool_b.to(device, dtype=amp_dtype, non_blocking=True)
            mask_b = mask_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                loss = model.compute_loss(
                    grids_b, seq_b, pool_b, mask_b, cfg_drop_prob=0.10, ink_weight=args.ink_weight
                )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            optimizer.step()
            scheduler.step()

            # EMA update
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.lerp_(p.data, 1.0 - ema_decay)

            global_step += 1
            ep_loss += loss.item()

            if wandb_enabled and global_step % 25 == 0:
                import wandb

                wandb.log(
                    {
                        "train/loss": loss.item(),
                        "train/lr": scheduler.get_last_lr()[0],
                        "train/grad_norm": grad_norm,
                        "train/epoch": epoch,
                    },
                    step=global_step,
                )

        avg_tr_loss = ep_loss / max(1, len(train_loader))

        # Validation loss on EMA model
        ema_model.eval()
        val_loss_sum = 0.0
        with torch.inference_mode():
            for grids_b, seq_b, pool_b, mask_b in val_loader:
                grids_b = grids_b.to(device, dtype=torch.long)
                seq_b = seq_b.to(device, dtype=amp_dtype)
                pool_b = pool_b.to(device, dtype=amp_dtype)
                mask_b = mask_b.to(device)
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    vloss = ema_model.compute_loss(
                        grids_b, seq_b, pool_b, mask_b, cfg_drop_prob=0.0, ink_weight=args.ink_weight
                    )
                val_loss_sum += vloss.item()
        avg_val_loss = val_loss_sum / max(1, len(val_loader))
        elapsed = (time.time() - t0) / 60.0
        print(
            f"Epoch {epoch:3d}/{args.epochs} | train_loss={avg_tr_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}m"
        )

        if wandb_enabled:
            import wandb

            wandb.log(
                {"eval/val_loss": avg_val_loss, "train/epoch_loss": avg_tr_loss, "train/epoch": epoch},
                step=global_step,
            )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(
                {"config": cfg.to_dict(), "state_dict": ema_model.state_dict(), "epoch": epoch, "val_loss": best_val_loss},
                ckpt_dir / "best_ema.pt",
            )

        # Render live visual progress gallery every sample_every epochs (and on final epoch)
        if epoch % args.sample_every == 0 or epoch == args.epochs:
            png_path = eval_dir / f"showcase_epoch_{epoch:03d}.png"
            rows = _render_showcase(
                ema_model,
                SHOWCASE_PROMPTS,
                clip_tok,
                clip_txt,
                device,
                png_path,
                title_prefix=f"[E{epoch}] ",
            )
            if wandb_enabled:
                import wandb

                tbl = wandb.Table(columns=["prompt", "rendered", "raw_ascii"])
                for pr, img, art in rows:
                    tbl.add_data(pr, wandb.Image(img), art)
                wandb.log(
                    {
                        "gallery/showcase_grid": wandb.Image(str(png_path)),
                        "gallery/showcase_table": tbl,
                    },
                    step=global_step,
                )

    elapsed_min = round((time.time() - t0) / 60.0, 2)
    final_dir = work_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    # Save final EMA weights + best EMA weights + config.json
    torch.save({"config": cfg.to_dict(), "state_dict": ema_model.state_dict()}, final_dir / "model_ema.pt")
    (final_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    # Render final showcase at showcase_9concepts.png
    _render_showcase(
        ema_model,
        SHOWCASE_PROMPTS,
        clip_tok,
        clip_txt,
        device,
        eval_dir / "showcase_9concepts.png",
        steps=24,
        guidance_scale=4.0,
    )

    # 4. Upload to Hugging Face Hub if HF_TOKEN is set
    if push_to_hf and hf_api is not None:
        print(f"\n[4/4] Uploading AsciiGridDiT weights & galleries to https://huggingface.co/{args.hf_output_repo} ...")
        hf_api.upload_folder(
            folder_path=str(final_dir),
            repo_id=args.hf_output_repo,
            repo_type="model",
            commit_message=f"Upload AsciiGridDiT ({n_params/1e6:.1f}M, {args.epochs} epochs, {elapsed_min}m)",
        )
        hf_api.upload_folder(
            folder_path=str(eval_dir),
            path_in_repo="eval_results",
            repo_id=args.hf_output_repo,
            repo_type="model",
            commit_message="Upload AsciiGridDiT rendered galleries",
        )
        print("[OK] Uploaded to Hugging Face Hub!")

    if wandb_enabled and wandb_run is not None:
        import wandb

        wandb.summary["train/elapsed_minutes"] = elapsed_min
        wandb.summary["eval/best_val_loss"] = best_val_loss
        if push_to_hf:
            wandb.summary["hub/model_url"] = f"https://huggingface.co/{args.hf_output_repo}"
        wandb.finish()

    summary = {
        "status": "completed",
        "elapsed_minutes": elapsed_min,
        "best_val_loss": round(best_val_loss, 4),
        "params_m": round(n_params / 1e6, 2),
        "gpu_name": gpu_name,
        "final_model_dir": str(final_dir),
        "hf_model_url": f"https://huggingface.co/{args.hf_output_repo}" if push_to_hf else None,
    }
    (work_dir / "DONE.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] ALL DONE in {elapsed_min} min! Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        work = (
            Path(sys.argv[sys.argv.index("--work-dir") + 1])
            if "--work-dir" in sys.argv
            else Path("/workspace/ascii_grid_run")
        )
        work.mkdir(parents=True, exist_ok=True)
        (work / "FAILED.json").write_text(
            json.dumps({"error": str(exc), "traceback": traceback.format_exc()}, indent=2),
            encoding="utf-8",
        )
        raise
