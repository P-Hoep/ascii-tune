#!/usr/bin/env python3
"""Quick CLI demo for generating or interpreting ASCII art with Qwen3-0.6B SVE-ASCII.

Examples:
    python scripts/inference.py --model-path outputs/sve_ascii_qwen3_0.6b/final \
        --mode generate --prompt "Draw a cute ASCII art cat holding a heart."

    python scripts/inference.py --model-path outputs/sve_ascii_qwen3_0.6b/final \
        --mode understand --art-file sample.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sve_ascii.prompts import (
    extract_art,
    format_generation_messages,
    format_understanding_direct_messages,
    strip_thinking,
)
from sve_ascii.trainer import DEFAULT_MODEL_ID, generate_predictions, load_model_and_tokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SVE-ASCII Qwen3-0.6B inference CLI.")
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--mode", type=str, default="generate", choices=["generate", "understand"])
    p.add_argument("--prompt", type=str, default="Draw an ASCII art of a sailboat on the water.")
    p.add_argument("--art-file", type=str, default=None)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--max-new-tokens", type=int, default=512)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer = load_model_and_tokenizer(args.model_path, for_inference=True)

    if args.mode == "generate":
        msgs = format_generation_messages(args.prompt)
        out = generate_predictions(
            model,
            tokenizer,
            [{"messages": msgs}],
            batch_size=1,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )[0]["raw_output"]
        art, has_tags = extract_art(out)
        print(f"--- Prompt: {args.prompt} (strict <art> tags: {has_tags}) ---")
        print(art)
    else:
        if not args.art_file:
            raise ValueError("--art-file is required in understand mode.")
        art = Path(args.art_file).read_text(encoding="utf-8")
        msgs = format_understanding_direct_messages(art)
        out = generate_predictions(
            model,
            tokenizer,
            [{"messages": msgs}],
            batch_size=1,
            max_new_tokens=128,
            temperature=0.0,
        )[0]["raw_output"]
        print("--- Interpretation ---")
        print(strip_thinking(out))


if __name__ == "__main__":
    main()
