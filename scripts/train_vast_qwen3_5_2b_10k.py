#!/usr/bin/env python3
"""Standalone unattended Qwen3.5-2B training script for Vast.ai (or any Linux CUDA GPU).

Zero Google Drive dependencies. Features:
- Auto-tunes micro-batch, grad_accum (effective batch 16), max_seq_len, and eval_batch_size
  for any GPU (B200/H200/H100/A100/RTX PRO 6000/L40S/RTX 5090/RTX 4090/L4).
- Token-driven auto-enable (no extra booleans):
    * WANDB_API_KEY present    -> full W&B telemetry (live Trainer metrics, dataset stats,
                                  eval deltas, galleries, and wandb.Table)
    * HF_TOKEN present         -> periodic checkpoint backup to HF Hub + final model upload
    * DEEPSEEK_API_KEY present -> DeepSeek-Flash VLM-as-Judge evaluation
- Writes DONE.json (or FAILED.json) in --work-dir so a local orchestrator notebook knows
  when to rsync outputs and destroy the Vast.ai rental.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
import traceback
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _flatten_eval_metrics(results_dict: Dict[str, Any], prefix: str) -> Dict[str, float]:
    flat: Dict[str, float] = {}
    for subset, block in results_dict.items():
        for kind, metrics in block.items():
            if isinstance(metrics, dict):
                for m_k, m_v in metrics.items():
                    if isinstance(m_v, (int, float)):
                        flat[f"{prefix}/{subset}/{kind}/{m_k}"] = m_v
    return flat


def _select_gpu_profile(vram_gb: float):
    if vram_gb >= 70:
        return False, 8, 2, 1280, 16, "80GB+ Enterprise (Full-FT BF16)"
    if vram_gb >= 35:
        return False, 4, 4, 1280, 8, "40-48GB (Full-FT BF16)"
    if vram_gb >= 28:
        return False, 2, 8, 1280, 6, "32GB RTX 5090 (Full-FT BF16)"
    if vram_gb >= 20:
        return False, 1, 16, 1024, 4, "24GB RTX 4090/L4 (Full-FT BF16 + 8-bit AdamW)"
    return True, 1, 16, 1024, 4, "16GB Fallback (LoRA)"


def _rows_to_samples(rows, split_name: str, default_source: str):
    from sve_ascii.dataset import AsciiSample, compute_art_dimensions

    out = []
    for idx, r in enumerate(rows):
        art = r.get("ascii_art") or ""
        if not art.strip():
            continue
        w = int(r["width"]) if r.get("width") else compute_art_dimensions(art)[0]
        h = int(r["height"]) if r.get("height") else compute_art_dimensions(art)[1]
        cat = str(r.get("category") or "Object").strip()
        desc = str(r.get("description") or f"a {cat.lower()}").strip().rstrip(".")
        out.append(
            AsciiSample(
                id=str(r.get("id") or f"{split_name}_{idx}"),
                ascii_art=art,
                category=cat,
                super_category=str(r.get("super_category") or "Others"),
                description=desc,
                width=w,
                height=h,
                source=str(r.get("source") or default_source),
            )
        )
    return out


def _run_full_benchmark(model, tokenizer, bench_dict, max_samples, judge_client, batch_size):
    from sve_ascii.evaluator import (
        evaluate_generation_offline,
        evaluate_generation_vlm_judge,
        evaluate_understanding_direct_offline,
        evaluate_understanding_llm_judge,
        evaluate_understanding_select_offline,
    )
    from sve_ascii.trainer import generate_predictions

    results: Dict[str, Any] = {}
    saved_preds: Dict[str, Any] = {}

    for subset in ["gen_recall", "gen_generalization"]:
        recs = bench_dict[subset][:max_samples] if max_samples else bench_dict[subset]
        preds = generate_predictions(
            model,
            tokenizer,
            recs,
            batch_size=batch_size,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
        )
        saved_preds[subset] = preds
        res = {"offline": evaluate_generation_offline(preds)["summary"]}
        if judge_client is not None:
            res["vlm_judge"] = evaluate_generation_vlm_judge(preds, judge_client)["summary"]
        results[subset] = res

    for subset in [
        "und_seen_direct",
        "und_unseen_direct",
        "und_seen_select",
        "und_unseen_select",
    ]:
        recs = bench_dict[subset][:max_samples] if max_samples else bench_dict[subset]
        preds = generate_predictions(
            model, tokenizer, recs, batch_size=batch_size, max_new_tokens=64
        )
        saved_preds[subset] = preds
        if subset.endswith("_select"):
            res = {"offline": evaluate_understanding_select_offline(preds)["summary"]}
        else:
            res = {"offline": evaluate_understanding_direct_offline(preds)["summary"]}
        if judge_client is not None:
            res["llm_judge"] = evaluate_understanding_llm_judge(preds, judge_client)["summary"]
        results[subset] = res

    return results, saved_preds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Qwen3.5-2B on SVE-ASCII 10K (Vast.ai / CUDA)")
    p.add_argument("--hf-dataset", default="p-hoep/ascii-art-sve-10k")
    p.add_argument("--hf-output-repo", default="p-hoep/sve-ascii-qwen3.5-2b-10k")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p.add_argument("--task-mode", default="joint", choices=["joint", "generation_only", "understanding_only"])
    p.add_argument("--epochs", type=float, default=6.0)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--save-total-limit", type=int, default=4)
    p.add_argument("--max-eval-samples", type=int, default=50)
    p.add_argument("--skip-baseline-eval", action="store_true")
    p.add_argument("--work-dir", default="/workspace/sve_ascii_run")
    p.add_argument("--wandb-project", default="sve-ascii-qwen3.5-2b")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir).resolve()
    data_cache_dir = work_dir / "data_cache"
    eval_dir = work_dir / "eval_results"
    output_dir = work_dir / f"checkpoints_{args.task_mode}"
    data_cache_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Non-interactive matplotlib backend for headless Vast.ai servers
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import torch
    import transformers
    from datasets import load_dataset

    from sve_ascii.dataset import (
        build_benchmark_records,
        build_sft_records,
        compute_dataset_stats,
        save_jsonl,
        save_samples_jsonl,
    )
    from sve_ascii.prompts import (
        extract_art,
        format_generation_messages,
        format_understanding_direct_messages,
        strip_thinking,
    )
    from sve_ascii.render import render_ascii_to_image
    from sve_ascii.trainer import (
        TrainConfig,
        generate_predictions,
        load_model_and_tokenizer,
        train_sve_ascii,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected on this machine.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    use_lora, batch_size, grad_accum, max_seq_len, eval_batch_size, gpu_profile = (
        _select_gpu_profile(vram_gb)
    )
    learning_rate = 2e-5 if not use_lora else 1.5e-4

    try:
        import bitsandbytes  # noqa: F401

        optimizer = "adamw_bnb_8bit"
    except ImportError:
        optimizer = "adamw_torch"

    # Token-driven auto-enable (zero redundant booleans)
    wandb_key = os.environ.get("WANDB_API_KEY", "").strip()
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()

    wandb_enabled = bool(wandb_key)
    push_to_hf = bool(hf_token)
    run_vlm_judge = bool(deepseek_key)

    print(f"[GPU] {gpu_name} ({vram_gb} GB) -> {gpu_profile}")
    print(f"      batch={batch_size}, grad_accum={grad_accum} (eff={batch_size*grad_accum}), max_seq_len={max_seq_len}")
    print(f"[FEATURE] W&B Logging   : {'ON' if wandb_enabled else 'OFF'}")
    print(f"[FEATURE] HF Hub Backup : {'ON (' + args.hf_output_repo + ')' if push_to_hf else 'OFF'}")
    print(f"[FEATURE] VLM-as-Judge  : {'ON (deepseek-flash)' if run_vlm_judge else 'OFF'}")

    if push_to_hf:
        from huggingface_hub import HfApi, login

        login(token=hf_token, add_to_git_credential=False)
        hf_api = HfApi(token=hf_token)
        hf_api.create_repo(repo_id=args.hf_output_repo, repo_type="model", exist_ok=True)
    else:
        hf_api = None

    run_name = f"vast-qwen3.5-2b-10k-{args.task_mode}-e{int(args.epochs)}"
    run_cfg_snapshot = {
        "platform": "vast.ai",
        "hf_dataset_id": args.hf_dataset,
        "hf_output_repo": args.hf_output_repo,
        "model_id": args.model_id,
        "task_mode": args.task_mode,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "gpu_profile": gpu_profile,
        "use_lora": use_lora,
        "epochs": args.epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "max_seq_len": max_seq_len,
        "optimizer": optimizer,
        "save_steps": args.save_steps,
        "seed": args.seed,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    (work_dir / "run_config.json").write_text(json.dumps(run_cfg_snapshot, indent=2), encoding="utf-8")

    wandb_run = None
    if wandb_enabled:
        import wandb

        os.environ["WANDB_LOG_MODEL"] = "false"
        os.environ["WANDB_WATCH"] = "false"
        os.environ["WANDB_PROJECT"] = args.wandb_project
        wandb.login(key=wandb_key, relogin=True)
        id_file = work_dir / "wandb_run_id.txt"
        if id_file.exists():
            run_id = id_file.read_text(encoding="utf-8").strip()
        else:
            run_id = uuid.uuid4().hex[:12]
            id_file.write_text(run_id, encoding="utf-8")
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=run_name,
            id=run_id,
            resume="allow",
            tags=["sve-ascii", "vast.ai", "qwen3.5-2b", gpu_name.lower().replace(" ", "-")],
            config=run_cfg_snapshot,
        )
        print(f"[OK] W&B run active: {wandb_run.url}")

    # 1. Load dataset from Hugging Face
    print(f"\n[1/5] Loading {args.hf_dataset} ...")
    hf_ds = load_dataset(args.hf_dataset, token=hf_token or None)
    expected_splits = [
        "train",
        "eval_gen_recall",
        "eval_gen_generalization",
        "eval_und_seen",
        "eval_und_unseen",
    ]
    splits = {name: _rows_to_samples(hf_ds[name], name, args.hf_dataset) for name in expected_splits}

    ds_log: Dict[str, Any] = {}
    for name, items in splits.items():
        st = compute_dataset_stats(items)
        print(f"  {name:24s} | n={st['count']:5d} | cats={st['unique_categories']:4d} | avg={st['avg_width']}x{st['avg_height']}")
        ds_log[f"dataset/{name}_count"] = st["count"]
        ds_log[f"dataset/{name}_unique_categories"] = st["unique_categories"]

    if "augmentation" in hf_ds["train"].column_names:
        for k, v in Counter(hf_ds["train"]["augmentation"]).most_common():
            ds_log[f"dataset/aug_{k}"] = v

    train_samples = splits["train"]
    sft_records = build_sft_records(
        train_samples,
        task_mode=args.task_mode,
        include_select_in_train=True,
        balance_understanding=True,
        seed=args.seed,
    )
    ds_log["dataset/sft_total_records"] = len(sft_records)
    all_categories = sorted({s.category for items in splits.values() for s in items})
    bench = build_benchmark_records(splits, all_categories=all_categories, seed=args.seed)

    save_samples_jsonl(train_samples, data_cache_dir / "train_samples.jsonl")
    save_jsonl(sft_records, data_cache_dir / f"train_sft_{args.task_mode}.jsonl")

    if wandb_enabled:
        import wandb

        wandb.summary.update(ds_log)

    # 2. Optional VLM judge & baseline eval
    judge_client = None
    if run_vlm_judge:
        from sve_ascii.seed_and_evolve import MultimodalClient

        judge_client = MultimodalClient(
            provider="deepseek",
            model="deepseek-flash",
            api_key=deepseek_key,
            temperature=0.0,
            enable_thinking=False,
        )

    base_results = None
    base_preds = None
    base_results_path = eval_dir / "base_results.json"
    base_preds_path = eval_dir / "base_preds.json"

    if not args.skip_baseline_eval:
        print("\n[2/5] Running baseline evaluation ...")
        if base_results_path.exists() and base_preds_path.exists():
            base_results = json.loads(base_results_path.read_text(encoding="utf-8"))
            base_preds = json.loads(base_preds_path.read_text(encoding="utf-8"))
            print("  Loaded cached baseline eval.")
        else:
            base_model, base_tok = load_model_and_tokenizer(args.model_id, for_inference=True)
            base_results, base_preds = _run_full_benchmark(
                base_model,
                base_tok,
                bench,
                max_samples=args.max_eval_samples,
                judge_client=judge_client,
                batch_size=eval_batch_size,
            )
            base_results_path.write_text(json.dumps(base_results, indent=2), encoding="utf-8")
            base_preds_path.write_text(json.dumps(base_preds, ensure_ascii=False), encoding="utf-8")
            del base_model
            gc.collect()
            torch.cuda.empty_cache()

        if wandb_enabled and base_results is not None:
            import wandb

            base_flat = _flatten_eval_metrics(base_results, "eval/base")
            wandb.log(base_flat)
            wandb.summary.update(base_flat)

    # 3. Train Qwen3.5-2B
    print("\n[3/5] Starting Qwen3.5-2B fine-tuning ...")
    n_val = max(1, min(400, int(len(sft_records) * 0.03)))
    val_sft = sft_records[:n_val]
    train_sft = sft_records[n_val:]

    cfg = TrainConfig(
        model_id=args.model_id,
        output_dir=str(output_dir),
        max_seq_len=max_seq_len,
        num_train_epochs=args.epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        auto_resume=True,
        optim=optimizer,
        freeze_vision_encoder=True,
        use_lora=use_lora,
        gradient_checkpointing=True,
        report_to="wandb" if wandb_enabled else "none",
        run_name=run_name,
        seed=args.seed,
    )

    t0 = time.time()
    final_model_dir = train_sve_ascii(train_sft, cfg=cfg, eval_records=val_sft)
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    print(f"[OK] Training finished in {elapsed_min} min -> {final_model_dir}")

    # Upload final weights immediately to Hugging Face Hub before eval (crash-safe backup!)
    if push_to_hf and hf_api is not None:
        print(f"\n[BACKUP] Uploading final weights to https://huggingface.co/{args.hf_output_repo} ...")
        hf_api.upload_folder(
            folder_path=str(final_model_dir),
            repo_id=args.hf_output_repo,
            repo_type="model",
            commit_message=f"Upload final Qwen3.5-2B SVE-ASCII weights ({gpu_name}, {elapsed_min}m)",
        )
        print("[OK] Final weights safely backed up to Hugging Face Hub!")

    # 4. Post-training eval & visual galleries
    print("\n[4/5] Running post-training evaluation & rendering galleries ...")
    if use_lora:
        from peft import PeftModel

        ft_base, ft_tok = load_model_and_tokenizer(args.model_id, for_inference=True)
        ft_model = PeftModel.from_pretrained(ft_base, str(final_model_dir))
    else:
        ft_model, ft_tok = load_model_and_tokenizer(str(final_model_dir), for_inference=True)

    ft_results, ft_preds = _run_full_benchmark(
        ft_model,
        ft_tok,
        bench,
        max_samples=args.max_eval_samples,
        judge_client=judge_client,
        batch_size=eval_batch_size,
    )
    (eval_dir / "ft_results.json").write_text(json.dumps(ft_results, indent=2), encoding="utf-8")
    (eval_dir / "ft_preds.json").write_text(json.dumps(ft_preds, ensure_ascii=False), encoding="utf-8")

    # Side-by-side comparison gallery
    if base_preds is not None:
        n_show = min(4, len(ft_preds["gen_generalization"]))
        fig, axes = plt.subplots(n_show, 2, figsize=(13, 4.0 * n_show))
        if n_show == 1:
            axes = [axes]
        comp_rows = []
        for i in range(n_show):
            instr = ft_preds["gen_generalization"][i]["instruction"]
            base_art, _ = extract_art(base_preds["gen_generalization"][i]["raw_output"])
            ft_art, _ = extract_art(ft_preds["gen_generalization"][i]["raw_output"])
            b_img = render_ascii_to_image(base_art or "(empty)", font_size=13)
            f_img = render_ascii_to_image(ft_art or "(empty)", font_size=13)
            comp_rows.append((instr, b_img, f_img, base_art, ft_art))
            axes[i][0].imshow(b_img)
            axes[i][0].set_title(f"Base Qwen3.5-2B\n{instr[:55]}", fontsize=9)
            axes[i][0].axis("off")
            axes[i][1].imshow(f_img)
            axes[i][1].set_title(f"SVE-ASCII Qwen3.5-2B (10K)\n{instr[:55]}", fontsize=9)
            axes[i][1].axis("off")
        plt.tight_layout()
        comp_png = eval_dir / "gallery_comparison.png"
        plt.savefig(comp_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        if wandb_enabled:
            import wandb

            comp_tbl = wandb.Table(
                columns=["instruction", "base_image", "ft_image", "base_ascii", "ft_ascii"]
            )
            for instr, b_img, f_img, b_art, f_art in comp_rows:
                comp_tbl.add_data(instr, wandb.Image(b_img), wandb.Image(f_img), b_art, f_art)
            wandb.log(
                {
                    "gallery/base_vs_ft_grid": wandb.Image(str(comp_png)),
                    "gallery/base_vs_ft_table": comp_tbl,
                }
            )

    # 9-concept round-trip showcase
    showcase_prompts = [
        "Draw an ASCII art of a sitting cat facing left.",
        "Draw an ASCII art of a friendly dog facing right.",
        "Draw an ASCII art of a sailboat on the water.",
        "Draw an ASCII art of a butterfly with detailed wings.",
        "Draw an ASCII art of a cozy house with a chimney.",
        "Draw an ASCII art of an acoustic guitar.",
        "Draw an ASCII art of a dragon.",
        "Draw an ASCII art of a steaming coffee mug.",
        "Draw an ASCII art of a rocket ship launching.",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    showcase_rows = []
    for ax, prompt in zip(axes.flat, showcase_prompts):
        out = generate_predictions(
            ft_model,
            ft_tok,
            [{"messages": format_generation_messages(prompt)}],
            batch_size=1,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
        )[0]["raw_output"]
        art, _ = extract_art(out)
        rt = generate_predictions(
            ft_model,
            ft_tok,
            [{"messages": format_understanding_direct_messages(art)}],
            batch_size=1,
            max_new_tokens=48,
            temperature=0.0,
        )[0]["raw_output"]
        rt_clean = strip_thinking(rt)
        art_img = render_ascii_to_image(art or "(empty)", font_size=13)
        showcase_rows.append((prompt, art_img, art, rt_clean))
        ax.imshow(art_img)
        ax.set_title(f"{prompt}\nRound-trip: {rt_clean[:44]}", fontsize=8.5)
        ax.axis("off")

    plt.tight_layout()
    showcase_png = eval_dir / "showcase_9concepts.png"
    plt.savefig(showcase_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if wandb_enabled:
        import wandb

        ft_flat = _flatten_eval_metrics(ft_results, "eval/ft")
        delta_flat = {}
        if base_results is not None:
            base_flat = _flatten_eval_metrics(base_results, "eval/base")
            for k_ft, v_ft in ft_flat.items():
                k_base = k_ft.replace("eval/ft/", "eval/base/", 1)
                if k_base in base_flat:
                    delta_flat[k_ft.replace("eval/ft/", "eval/delta/", 1)] = round(
                        v_ft - base_flat[k_base], 4
                    )

        sc_tbl = wandb.Table(
            columns=["prompt", "rendered_art", "raw_ascii", "round_trip_understanding"]
        )
        for prompt, art_img, art, rt_clean in showcase_rows:
            sc_tbl.add_data(prompt, wandb.Image(art_img), art, rt_clean)

        wandb.log(
            {
                **ft_flat,
                **delta_flat,
                "gallery/showcase_9concepts_grid": wandb.Image(str(showcase_png)),
                "gallery/showcase_9concepts_table": sc_tbl,
            }
        )
        wandb.summary.update(ft_flat)
        wandb.summary.update(delta_flat)
        wandb.summary["train/elapsed_minutes"] = elapsed_min
        if push_to_hf:
            wandb.summary["hub/model_url"] = f"https://huggingface.co/{args.hf_output_repo}"

    # Upload eval artifacts to HF Hub as well
    if push_to_hf and hf_api is not None:
        hf_api.upload_folder(
            folder_path=str(eval_dir),
            path_in_repo="eval_results",
            repo_id=args.hf_output_repo,
            repo_type="model",
            commit_message="Upload evaluation results & rendered galleries",
        )

    if wandb_enabled and wandb_run is not None:
        import wandb

        wandb.finish()

    summary = {
        "status": "completed",
        "elapsed_minutes": elapsed_min,
        "gpu_name": gpu_name,
        "final_model_dir": str(final_model_dir),
        "hf_model_url": f"https://huggingface.co/{args.hf_output_repo}" if push_to_hf else None,
        "ft_results": ft_results,
    }
    (work_dir / "DONE.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n[5/5] ALL DONE! Wrote DONE.json.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        work = Path(sys.argv[sys.argv.index("--work-dir") + 1]) if "--work-dir" in sys.argv else Path("/workspace/sve_ascii_run")
        work.mkdir(parents=True, exist_ok=True)
        (work / "FAILED.json").write_text(
            json.dumps({"error": str(exc), "traceback": traceback.format_exc()}, indent=2),
            encoding="utf-8",
        )
        raise
