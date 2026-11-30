#!/usr/bin/env python3
"""Local Mac (Apple Silicon MPS / CPU) inference script for fine-tuned Qwen3-0.6B SVE-ASCII.

Put your downloaded Google Drive checkpoint files inside:
    models/qwen3-0.6b/

Usage:
    # Interactive mode (type prompts directly in your Mac terminal)
    python3 scripts/run_mac_0_6b.py

    # Single prompt mode
    python3 scripts/run_mac_0_6b.py --prompt "Draw a cute ASCII art cat."

    # Custom checkpoint path & save rendered PNG
    python3 scripts/run_mac_0_6b.py --model-dir models/qwen3-0.6b --prompt "a sailboat" --save-png out.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sve_ascii.prompts import (
    extract_art,
    format_generation_messages,
    format_understanding_direct_messages,
    strip_thinking,
)
from sve_ascii.render import save_ascii_image

DEFAULT_LOCAL_DIR = ROOT / "models" / "qwen3-0.6b"


def pick_mac_device() -> tuple[torch.device, torch.dtype]:
    """Select Apple Silicon MPS if available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype
    return torch.device("cpu"), torch.float32


def load_local_qwen3_0_6b(model_dir: Path, base_model_id: str = "Qwen/Qwen3-0.6B"):
    """Load a local full-parameter or LoRA Qwen3-0.6B checkpoint for Mac inference."""
    if not model_dir.exists() or not any(model_dir.glob("*.json")):
        raise FileNotFoundError(
            f"No model files found in {model_dir}.\n"
            f"Download your Google Drive checkpoint folder (e.g. 'final/') and place "
            f"config.json, model.safetensors, tokenizer.json, etc. inside:\n"
            f"    {model_dir}"
        )

    device, dtype = pick_mac_device()
    print(f"Loading Qwen3-0.6B from {model_dir} on {device} ({dtype})...")

    is_lora = (model_dir / "adapter_config.json").exists()
    if is_lora:
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            base_model_id, torch_dtype=dtype, trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base, str(model_dir))
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=dtype, trust_remote_code=True
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.to(device)
    model.eval()
    return model, tokenizer, device


def _apply_template(tokenizer, messages) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


@torch.inference_mode()
def generate_ascii(
    model,
    tokenizer,
    device: torch.device,
    prompt: str,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    max_new_tokens: int = 384,
) -> tuple[str, bool]:
    """Generate ASCII art using Qwen3's recommended non-thinking sampling."""
    text = _apply_template(tokenizer, format_generation_messages(prompt))
    inputs = tokenizer(text, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    do_sample = temperature > 0.0
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)

    out = model.generate(**inputs, **gen_kwargs)
    decoded = tokenizer.decode(out[0][input_len:], skip_special_tokens=True)
    return extract_art(decoded)


@torch.inference_mode()
def understand_ascii(
    model,
    tokenizer,
    device: torch.device,
    ascii_art: str,
    max_new_tokens: int = 64,
) -> str:
    """Interpret an ASCII art string."""
    text = _apply_template(tokenizer, format_understanding_direct_messages(ascii_art))
    inputs = tokenizer(text, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(out[0][input_len:], skip_special_tokens=True)
    return strip_thinking(decoded)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run fine-tuned Qwen3-0.6B ASCII art model locally on Mac.")
    p.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_LOCAL_DIR,
        help="Path to local checkpoint directory (default: models/qwen3-0.6b).",
    )
    p.add_argument("--prompt", type=str, default=None, help="Single prompt to draw (omit for interactive mode).")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--save-png", type=Path, default=None, help="Optional path to save rendered PNG.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer, device = load_local_qwen3_0_6b(args.model_dir)

    if args.prompt:
        art, strict = generate_ascii(
            model,
            tokenizer,
            device,
            args.prompt,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
        )
        print(f"\n--- {args.prompt} (strict <art>: {strict}) ---\n")
        print(art)
        if args.save_png:
            save_ascii_image(art, args.save_png)
            print(f"\nSaved PNG to {args.save_png}")
        return

    print("\nSVE-ASCII Qwen3-0.6B Interactive Mode (Mac)")
    print("Type what you want drawn (e.g. 'a cat', 'a sailboat on water').")
    print("Commands: /understand (paste ASCII art), /save <file.png>, /quit\n")

    last_art = ""
    while True:
        try:
            user_in = input("Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_in:
            continue
        if user_in.lower() in {"/quit", "/exit", "quit", "exit"}:
            break
        if user_in.startswith("/save"):
            parts = user_in.split(maxsplit=1)
            out_path = Path(parts[1]) if len(parts) > 1 else Path("ascii_out.png")
            if not last_art:
                print("Generate an ASCII art first.")
            else:
                save_ascii_image(last_art, out_path)
                print(f"Saved PNG to {out_path}")
            continue
        if user_in == "/understand":
            print("Paste ASCII art below, then press Enter on an empty line:")
            lines = []
            while True:
                ln = input()
                if ln == "":
                    break
                lines.append(ln)
            if lines:
                ans = understand_ascii(model, tokenizer, device, "\n".join(lines))
                print(f"\nInterpretation: {ans}\n")
            continue

        prompt = user_in if "ascii" in user_in.lower() else f"Draw an ASCII art of {user_in}."
        art, strict = generate_ascii(
            model,
            tokenizer,
            device,
            prompt,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
        )
        last_art = art
        print(f"\n{art}\n")


if __name__ == "__main__":
    main()
