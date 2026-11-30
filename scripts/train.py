#!/usr/bin/env python3
"""Train Qwen3-0.6B with SVE-ASCII Unified Instruction Tuning (Section 3.3).

Example (Full-parameter fine-tuning — fits on a single 16GB Colab T4):
    python scripts/train.py \
        --train-jsonl data/train_sft_joint.jsonl \
        --output-dir outputs/sve_ascii_qwen3_0.6b \
        --epochs 5 --lr 3e-5

Example (LoRA fine-tuning):
    python scripts/train.py \
        --train-jsonl data/train_sft_joint.jsonl \
        --output-dir outputs/sve_ascii_qwen3_0.6b_lora \
        --use-lora --epochs 5 --lr 2e-4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sve_ascii.dataset import load_jsonl
from sve_ascii.trainer import DEFAULT_MODEL_ID, TrainConfig, train_sve_ascii


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune Qwen3-0.6B for SVE-ASCII.")
    p.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--train-jsonl", type=str, default="data/train_sft_joint.jsonl")
    p.add_argument("--output-dir", type=str, default="outputs/sve_ascii_qwen3_0.6b")
    p.add_argument("--epochs", type=float, default=5.0)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--use-lora", action="store_true")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    records = load_jsonl(args.train_jsonl)
    print(f"Loaded {len(records)} SFT records from {args.train_jsonl}")

    n_val = max(1, int(len(records) * args.val_ratio)) if args.val_ratio > 0 else 0
    eval_records = records[:n_val] if n_val > 0 else None
    train_records = records[n_val:] if n_val > 0 else records

    cfg = TrainConfig(
        model_id=args.model_id,
        output_dir=args.output_dir,
        max_seq_len=args.max_seq_len,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        seed=args.seed,
    )
    final_dir = train_sve_ascii(train_records, cfg=cfg, eval_records=eval_records)
    print(f"Training complete! Final model saved to: {final_dir}")


if __name__ == "__main__":
    main()
