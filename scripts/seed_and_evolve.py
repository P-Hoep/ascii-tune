#!/usr/bin/env python3
"""Run the 3-stage Seed-and-Evolve data synthesis pipeline (Section 3.1).

Example:
    export GEMINI_API_KEY="your-key"
    python scripts/seed_and_evolve.py \
        --seeds-jsonl data/train_seeds.jsonl \
        --output-jsonl data/evolved_samples.jsonl \
        --provider gemini --model gemini-2.5-flash --max-seeds 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sve_ascii.dataset import AsciiSample, load_jsonl
from sve_ascii.seed_and_evolve import MultimodalClient, run_seed_and_evolve_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SVE-ASCII Seed-and-Evolve synthesis.")
    p.add_argument("--seeds-jsonl", type=str, default="data/train_seeds.jsonl")
    p.add_argument("--output-jsonl", type=str, default="data/evolved_samples.jsonl")
    p.add_argument("--provider", type=str, default="deepseek", choices=["deepseek", "gemini", "openai"])
    p.add_argument("--model", type=str, default="deepseek-flash")
    p.add_argument("--base-url", type=str, default=None, help="Optional OpenAI-compatible base URL.")
    p.add_argument("--max-seeds", type=int, default=100)
    p.add_argument("--no-refinement", action="store_true", help="Skip Stage III visual refinement.")
    p.add_argument("--temperature", type=float, default=0.7)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.seeds_jsonl)
    seeds = [AsciiSample(**r) for r in rows]
    print(f"Loaded {len(seeds)} seed samples from {args.seeds_jsonl}")

    client = MultimodalClient(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        temperature=args.temperature,
    )

    evolved = run_seed_and_evolve_batch(
        seeds=seeds,
        output_path=args.output_jsonl,
        client=client,
        max_seeds=args.max_seeds,
        enable_refinement=not args.no_refinement,
    )
    print(f"Done! Total evolved samples saved in {args.output_jsonl}: {len(evolved)}")


if __name__ == "__main__":
    main()
