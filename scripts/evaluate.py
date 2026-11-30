#!/usr/bin/env python3
"""Evaluate a Qwen3-0.6B (base or fine-tuned) model on ASCIIArt-Bench subsets.

Runs:
- Generation: Recall Subset & Generalization Subset
- Understanding: Seen & Unseen (both Direct Understanding & Category Selection)
- Offline metrics (always) + optional VLM-as-Judge (Gemini / OpenAI)

Example (Offline metrics only — zero API cost):
    python scripts/evaluate.py \
        --model-path outputs/sve_ascii_qwen3_0.6b/final \
        --benchmark-dir data/benchmark \
        --output-dir eval_results/finetuned

Example (With Gemini VLM-as-Judge, matching Appendix C):
    export GEMINI_API_KEY="your-key"
    python scripts/evaluate.py \
        --model-path outputs/sve_ascii_qwen3_0.6b/final \
        --benchmark-dir data/benchmark \
        --output-dir eval_results/finetuned \
        --judge-provider gemini --judge-model gemini-2.5-flash
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sve_ascii.dataset import load_jsonl, save_jsonl
from sve_ascii.evaluator import (
    evaluate_generation_offline,
    evaluate_generation_vlm_judge,
    evaluate_understanding_direct_offline,
    evaluate_understanding_llm_judge,
    evaluate_understanding_select_offline,
)
from sve_ascii.seed_and_evolve import MultimodalClient
from sve_ascii.trainer import generate_predictions, load_model_and_tokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate SVE-ASCII model on ASCIIArt-Bench.")
    p.add_argument("--model-path", type=str, required=True, help="HF model ID or local checkpoint dir.")
    p.add_argument("--benchmark-dir", type=str, default="data/benchmark")
    p.add_argument("--output-dir", type=str, default="eval_results")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-samples", type=int, default=None, help="Limit samples per subset for quick runs.")
    p.add_argument("--judge-provider", type=str, default=None, choices=["deepseek", "gemini", "openai"])
    p.add_argument("--judge-model", type=str, default="deepseek-flash")
    p.add_argument("--judge-base-url", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    bench_dir = Path(args.benchmark_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.model_path}...")
    model, tokenizer = load_model_and_tokenizer(args.model_path, for_inference=True)

    judge_client: Optional[MultimodalClient] = None
    if args.judge_provider:
        judge_client = MultimodalClient(
            provider=args.judge_provider,
            model=args.judge_model,
            base_url=args.judge_base_url,
            temperature=0.0,
        )

    summary_report: Dict[str, Any] = {"model_path": args.model_path, "results": {}}

    # 1. Generation Subsets
    for subset in ["gen_recall", "gen_generalization"]:
        path = bench_dir / f"{subset}.jsonl"
        if not path.exists():
            continue
        recs = load_jsonl(path)
        if args.max_samples:
            recs = recs[: args.max_samples]

        print(f"\nRunning inference on {subset} ({len(recs)} samples)...")
        preds = generate_predictions(
            model, tokenizer, recs, batch_size=args.batch_size, max_new_tokens=512
        )
        save_jsonl(preds, out_dir / f"{subset}_preds.jsonl")

        offline = evaluate_generation_offline(preds)
        subset_summary: Dict[str, Any] = {"offline": offline["summary"]}

        if judge_client is not None:
            print(f"Running VLM-as-Judge on {subset}...")
            vlm = evaluate_generation_vlm_judge(preds, judge_client)
            subset_summary["vlm_judge"] = vlm["summary"]
            save_jsonl(vlm["per_sample"], out_dir / f"{subset}_vlm_judge.jsonl")

        summary_report["results"][subset] = subset_summary

    # 2. Understanding Subsets (Direct & Select, Seen & Unseen)
    for subset in [
        "und_seen_direct",
        "und_unseen_direct",
        "und_seen_select",
        "und_unseen_select",
    ]:
        path = bench_dir / f"{subset}.jsonl"
        if not path.exists():
            continue
        recs = load_jsonl(path)
        if args.max_samples:
            recs = recs[: args.max_samples]

        print(f"\nRunning inference on {subset} ({len(recs)} samples)...")
        preds = generate_predictions(
            model, tokenizer, recs, batch_size=args.batch_size, max_new_tokens=64
        )
        save_jsonl(preds, out_dir / f"{subset}_preds.jsonl")

        if subset.endswith("_select"):
            offline = evaluate_understanding_select_offline(preds)
        else:
            offline = evaluate_understanding_direct_offline(preds)

        subset_summary = {"offline": offline["summary"]}
        if judge_client is not None:
            print(f"Running LLM-as-Judge on {subset}...")
            llm_j = evaluate_understanding_llm_judge(preds, judge_client)
            subset_summary["llm_judge"] = llm_j["summary"]
            save_jsonl(llm_j["per_sample"], out_dir / f"{subset}_llm_judge.jsonl")

        summary_report["results"][subset] = subset_summary

    report_path = out_dir / "summary.json"
    report_path.write_text(json.dumps(summary_report, indent=2), encoding="utf-8")
    print(f"\nEvaluation Summary saved to {report_path}:")
    print(json.dumps(summary_report, indent=2))


if __name__ == "__main__":
    main()
