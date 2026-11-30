#!/usr/bin/env python3
"""Download, clean, split, and format public human-drawn ASCII art datasets for SVE-ASCII.

Example:
    python scripts/prepare_data.py --sources apehex asciibench --output-dir data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sve_ascii.dataset import (
    AsciiSample,
    build_benchmark_records,
    build_sft_records,
    compute_dataset_stats,
    deduplicate_samples,
    load_apehex_asciiart,
    load_asciibench_dataset,
    load_asciieval_dataset,
    load_asciitune_dataset,
    load_jsonl,
    save_jsonl,
    save_samples_jsonl,
    split_train_and_benchmark,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare SVE-ASCII training & benchmark datasets.")
    p.add_argument(
        "--sources",
        nargs="+",
        default=["asciieval", "asciitune", "asciibench", "apehex"],
        choices=["asciieval", "asciitune", "asciibench", "apehex"],
        help="Public human-drawn ASCII art sources to load.",
    )
    p.add_argument(
        "--extra-evolved-jsonl",
        type=str,
        default=None,
        help="Optional JSONL produced by scripts/seed_and_evolve.py to merge into train.",
    )
    p.add_argument("--output-dir", type=str, default="data")
    p.add_argument(
        "--task-mode",
        type=str,
        default="joint",
        choices=["joint", "generation_only", "understanding_only"],
        help="Training task mode (use generation_only / understanding_only for Table 4 ablation).",
    )
    p.add_argument("--no-select-in-train", action="store_true")
    p.add_argument("--min-lines", type=int, default=4)
    p.add_argument("--max-lines", type=int, default=24)
    p.add_argument("--min-width", type=int, default=8)
    p.add_argument("--max-width", type=int, default=64)
    p.add_argument("--min-non-space", type=int, default=20)
    p.add_argument("--max-chars", type=int, default=900)
    p.add_argument("--eval-size", type=int, default=100, help="Samples per benchmark subset (paper: 100).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    filter_kw = dict(
        min_lines=args.min_lines,
        max_lines=args.max_lines,
        min_width=args.min_width,
        max_width=args.max_width,
        min_non_space_chars=args.min_non_space,
        max_chars=args.max_chars,
    )

    raw_samples: list[AsciiSample] = []
    if "asciieval" in args.sources:
        print("Loading ASCIIEval/ASCIIEval (signature-cleaned, structure-only)...")
        ae = load_asciieval_dataset(**filter_kw, structure_only=True)
        print(f"  -> {len(ae)} valid samples from ASCIIEval")
        raw_samples.extend(ae)

    if "asciitune" in args.sources:
        print("Loading ASCIIEval/ASCIITune (train.jsonl)...")
        at = load_asciitune_dataset(**filter_kw)
        print(f"  -> {len(at)} valid samples from ASCIITune")
        raw_samples.extend(at)

    if "asciibench" in args.sources:
        print("Loading KerryLuo/ASCIIBench (final_dataset.jsonl)...")
        ab = load_asciibench_dataset(
            cache_path=out_dir / "raw" / "asciibench_final_dataset.jsonl",
            **filter_kw,
        )
        print(f"  -> {len(ab)} valid samples from ASCIIBench")
        raw_samples.extend(ab)

    if "apehex" in args.sources:
        print("Loading apehex/ascii-art (asciiart config) from Hugging Face...")
        apehex = load_apehex_asciiart(**filter_kw)
        print(f"  -> {len(apehex)} valid samples from apehex/ascii-art")
        raw_samples.extend(apehex)

    deduped = deduplicate_samples(raw_samples)
    print(f"After deduplication: {len(deduped)} unique ASCII art samples.")

    splits = split_train_and_benchmark(
        deduped,
        seen_eval_size=args.eval_size,
        unseen_eval_size=args.eval_size,
        gen_recall_size=args.eval_size,
        gen_generalization_size=args.eval_size,
        seed=args.seed,
    )

    train_samples = list(splits["train"])
    if args.extra_evolved_jsonl:
        evolved_rows = load_jsonl(args.extra_evolved_jsonl)
        evolved_samples = [AsciiSample(**row) for row in evolved_rows]
        print(f"Merging {len(evolved_samples)} Seed-and-Evolve samples into train.")
        train_samples = deduplicate_samples(train_samples + evolved_samples)

    # Save raw seed pool for optional Seed-and-Evolve expansion
    save_samples_jsonl(train_samples, out_dir / "train_seeds.jsonl")

    # Build SFT training records
    sft_records = build_sft_records(
        train_samples,
        task_mode=args.task_mode,
        include_select_in_train=not args.no_select_in_train,
        seed=args.seed,
    )
    save_jsonl(sft_records, out_dir / f"train_sft_{args.task_mode}.jsonl")

    # Build benchmark records
    all_categories = sorted({s.category for s in deduped})
    bench = build_benchmark_records(splits, all_categories=all_categories, seed=args.seed)
    bench_dir = out_dir / "benchmark"
    for name, recs in bench.items():
        save_jsonl(recs, bench_dir / f"{name}.jsonl")

    # Print & save Table 5-style statistics
    stats = {
        "total_unique_samples": len(deduped),
        "train_art_samples": len(train_samples),
        "train_sft_records": len(sft_records),
        "task_mode": args.task_mode,
        "splits": {k: compute_dataset_stats(v) for k, v in splits.items()},
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print("\nDataset Summary:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
