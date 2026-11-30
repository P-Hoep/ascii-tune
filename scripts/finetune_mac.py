#!/usr/bin/env python3
"""Continue fine-tuning the local models/qwen3-0.6b checkpoint on a Mac (MPS) with LoRA.

Two subcommands:

  eval   Score a model on held-out human-drawn art (ASCIIArt-Bench generation subsets):
         - held-out NLL / perplexity of the reference art (lower = closer to human art)
         - offline generation diagnostics (format, loops, structure, density)
         - a rendered PNG contact sheet of the generations for eyeballing
             python scripts/finetune_mac.py eval --model-dir models/qwen3-0.6b --tag before

  train  LoRA fine-tune on data/train_sft_joint.jsonl (generation records by default),
         track held-out loss, keep the best adapter, and save a merged full model.
             python scripts/finetune_mac.py train --output-dir models/qwen3-0.6b-tuned

The source checkpoint is never modified.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sve_ascii.dataset import load_jsonl  # noqa: E402
from sve_ascii.evaluator import evaluate_generation_offline  # noqa: E402
from sve_ascii.prompts import extract_art, format_generation_messages  # noqa: E402
from sve_ascii.render import render_ascii_to_image  # noqa: E402
from sve_ascii.trainer import (  # noqa: E402
    DynamicPadCollator,
    SveAsciiSFTDataset,
    _apply_chat_template_safe,
)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

BENCH_GEN_FILES = ["gen_recall.jsonl", "gen_generalization.jsonl"]


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(model_dir: str, device: torch.device, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    model.to(device)
    return model, tok


def heldout_records(bench_dir: Path) -> List[Dict[str, Any]]:
    """Benchmark generation items turned into SFT records (prompt -> human reference art)."""
    recs = []
    for name in BENCH_GEN_FILES:
        for r in load_jsonl(bench_dir / name):
            recs.append(
                {
                    "id": r["id"],
                    "subset": r.get("subset"),
                    "instruction": r["instruction"],
                    "messages": format_generation_messages(r["instruction"], r["reference_art"]),
                }
            )
    return recs


@torch.no_grad()
def heldout_loss(model, ds, device, batch_size: int = 8) -> float:
    """Token-weighted mean NLL over the assistant tokens of a tokenized dataset."""
    model.eval()
    collate = DynamicPadCollator(ds.tokenizer.pad_token_id)
    total, n_tok = 0.0, 0
    for batch in DataLoader(ds, batch_size=batch_size, collate_fn=collate):
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        shift_logits = logits[:, :-1].float()
        shift_labels = batch["labels"][:, 1:]
        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total += loss.item()
        n_tok += (shift_labels != -100).sum().item()
    return total / max(1, n_tok)


@torch.no_grad()
def generate(model, tok, device, instructions: List[str], batch_size: int = 8,
             max_new_tokens: int = 448) -> List[str]:
    model.eval()
    tok.padding_side = "left"
    outs: List[str] = []
    for i in range(0, len(instructions), batch_size):
        prompts = [
            _apply_chat_template_safe(tok, format_generation_messages(ins), add_generation_prompt=True)
            for ins in instructions[i : i + batch_size]
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy -> deterministic, comparable before/after
            repetition_penalty=1.05,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  generated {min(i + batch_size, len(instructions))}/{len(instructions)}", flush=True)
    tok.padding_side = "right"
    return outs


def contact_sheet(items: List[Dict[str, str]], path: Path, cols: int = 4) -> None:
    tiles = []
    for it in items:
        art, _ = extract_art(it["raw_output"])
        img = render_ascii_to_image(art or "(empty)", font_size=12, padding=10,
                                    max_width_px=420, max_height_px=360)
        img.thumbnail((420, 360))
        tile = Image.new("RGB", (430, 395), "white")
        tile.paste(img, (5, 30))
        ImageDraw.Draw(tile).text((8, 8), it["instruction"][:60], fill=(200, 0, 0))
        tiles.append(tile)
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * 430, rows * 395), (230, 230, 230))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * 430, (k // cols) * 395))
    sheet.save(path)


def cmd_eval(args) -> None:
    device = pick_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(args.model_dir, device)

    recs = heldout_records(Path(args.bench_dir))
    ds = SveAsciiSFTDataset(recs, tok, max_seq_len=args.max_seq_len)
    nll = heldout_loss(model, ds, device)
    print(f"[{args.tag}] held-out NLL={nll:.4f}  ppl={math.exp(nll):.3f}")

    rng = random.Random(0)
    per_subset: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        per_subset.setdefault(r["subset"], []).append(r)
    sample = []
    for subset, rs in sorted(per_subset.items()):
        sample += rng.sample(rs, min(args.n_gen, len(rs)))

    t0 = time.time()
    raw = generate(model, tok, device, [r["instruction"] for r in sample])
    preds = [{"id": r["id"], "subset": r["subset"], "instruction": r["instruction"], "raw_output": o}
             for r, o in zip(sample, raw)]
    metrics = {"tag": args.tag, "model_dir": args.model_dir, "heldout_nll": round(nll, 4),
               "heldout_ppl": round(math.exp(nll), 4), "gen_seconds": round(time.time() - t0, 1)}
    for subset in sorted(per_subset):
        sp = [p for p in preds if p["subset"] == subset]
        metrics[subset] = evaluate_generation_offline(sp)["summary"]

    (out_dir / f"{args.tag}_metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out_dir / f"{args.tag}_generations.jsonl", "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    contact_sheet(preds[:16], out_dir / f"{args.tag}_sheet.png")
    print(json.dumps(metrics, indent=2))


def cmd_train(args) -> None:
    from peft import LoraConfig, TaskType, get_peft_model

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = pick_device()
    out_dir = Path(args.output_dir)
    work_dir = out_dir.with_name(out_dir.name + "-work")
    work_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_model(args.model_dir, device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.print_trainable_parameters()

    records = load_jsonl(args.train_jsonl)
    if args.tasks != "all":
        keep = set(args.tasks.split(","))
        records = [r for r in records if r.get("task") in keep]
    random.shuffle(records)
    if args.max_train:
        records = records[: args.max_train]
    train_ds = SveAsciiSFTDataset(records, tok, max_seq_len=args.max_seq_len)
    val_ds = SveAsciiSFTDataset(heldout_records(Path(args.bench_dir)), tok, max_seq_len=args.max_seq_len)
    print(f"train samples={len(train_ds)}  held-out samples={len(val_ds)}")

    # Length-bucketed batches cut padding waste (big win on MPS).
    order = sorted(range(len(train_ds)), key=lambda i: len(train_ds[i]["input_ids"]))
    batches = [order[i : i + args.batch_size] for i in range(0, len(order), args.batch_size)]
    collate = DynamicPadCollator(tok.pad_token_id)

    steps_per_epoch = math.ceil(len(batches) / args.grad_accum)
    total_steps = int(steps_per_epoch * args.epochs)
    warmup = max(1, int(0.03 * total_steps))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup)
        * (0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total_steps))))),
    )

    best = heldout_loss(model, val_ds, device)
    print(f"step 0  held-out NLL={best:.4f}", flush=True)
    log = [{"step": 0, "heldout_nll": best}]
    model.save_pretrained(work_dir / "best_adapter")

    step, micro, run_loss, t0 = 0, 0, 0.0, time.time()
    epochs_int = math.ceil(args.epochs)
    done = False
    for ep in range(epochs_int):
        random.shuffle(batches)
        model.train()
        for b in batches:
            batch = collate([train_ds[i] for i in b])
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            run_loss += loss.item()
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                el = time.time() - t0
                print(f"ep {ep} step {step}/{total_steps}  train_loss={run_loss / args.log_every:.4f}  "
                      f"lr={sched.get_last_lr()[0]:.2e}  {el / step:.2f}s/step  "
                      f"eta {el / step * (total_steps - step) / 60:.0f}m", flush=True)
                run_loss = 0.0
            if step % args.eval_every == 0 or step == total_steps:
                v = heldout_loss(model, val_ds, device)
                log.append({"step": step, "heldout_nll": v})
                tag = ""
                if v < best:
                    best = v
                    model.save_pretrained(work_dir / "best_adapter")
                    tag = "  (new best, saved)"
                print(f"step {step}  held-out NLL={v:.4f}{tag}", flush=True)
                (work_dir / "val_log.json").write_text(json.dumps(log, indent=2))
                model.train()
            if step >= total_steps:
                done = True
                break
        if done:
            break

    # Merge the best adapter into a fresh copy of the source weights and save in bf16.
    from peft import PeftModel

    del model, opt
    if device.type == "mps":
        torch.mps.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, str(work_dir / "best_adapter")).merge_and_unload()
    merged = merged.to(torch.bfloat16)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    for extra in ("generation_config.json", "chat_template.jinja"):
        src = Path(args.model_dir) / extra
        if src.exists() and not (out_dir / extra).exists():
            (out_dir / extra).write_bytes(src.read_bytes())
    print(f"best held-out NLL={best:.4f}  merged model saved to {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval")
    e.add_argument("--model-dir", default=str(ROOT / "models" / "qwen3-0.6b"))
    e.add_argument("--bench-dir", default=str(ROOT / "data" / "benchmark"))
    e.add_argument("--out-dir", default=str(ROOT / "eval_results" / "mac"))
    e.add_argument("--tag", default="eval")
    e.add_argument("--n-gen", type=int, default=24, help="Generations per subset.")
    e.add_argument("--max-seq-len", type=int, default=768)

    t = sub.add_parser("train")
    t.add_argument("--model-dir", default=str(ROOT / "models" / "qwen3-0.6b"))
    t.add_argument("--train-jsonl", default=str(ROOT / "data" / "train_sft_joint.jsonl"))
    t.add_argument("--bench-dir", default=str(ROOT / "data" / "benchmark"))
    t.add_argument("--output-dir", default=str(ROOT / "models" / "qwen3-0.6b-tuned"))
    t.add_argument("--tasks", default="generation", help="Comma list of tasks, or 'all'.")
    t.add_argument("--max-train", type=int, default=0)
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--max-seq-len", type=int, default=768)
    t.add_argument("--lora-r", type=int, default=32)
    t.add_argument("--lora-alpha", type=int, default=64)
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--eval-every", type=int, default=100)
    t.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    {"eval": cmd_eval, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
