"""Qwen3-0.6B Unified Instruction-Tuning & Inference for SVE-ASCII (Section 3.3).

Key Qwen3-0.6B adaptations:
- Explicitly passes `enable_thinking=False` to `tokenizer.apply_chat_template` so Qwen3
  outputs direct `<art>...</art>` or concise interpretations without wasting tokens on
  `<think>...</think>` reasoning blocks.
- Masks all system/user prompt tokens to `-100` so cross-entropy loss matches Eq. (5)
  strictly over target tokens y given x.
- Supports both Full-Parameter Fine-Tuning (paper default; fits easily on a 16GB Colab T4
  for 0.6B!) and LoRA (`peft`) for even lower VRAM / faster iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)


DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"


@dataclass
class TrainConfig:
    model_id: str = DEFAULT_MODEL_ID
    output_dir: str = "outputs/sve_ascii_qwen3_0.6b"
    max_seq_len: int = 1024
    num_train_epochs: float = 5.0
    learning_rate: float = 3e-5
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    logging_steps: int = 20
    save_strategy: str = "epoch"
    save_steps: int = 200
    save_total_limit: int = 3
    auto_resume: bool = True
    optim: str = "adamw_torch"
    freeze_vision_encoder: bool = True
    use_lora: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    gradient_checkpointing: bool = True
    report_to: str = "none"
    run_name: Optional[str] = None
    seed: int = 42


def _apply_chat_template_safe(
    tokenizer: PreTrainedTokenizerBase,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool,
) -> str:
    """Apply chat template with `enable_thinking=False` when supported (Qwen3)."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


class SveAsciiSFTDataset(Dataset):
    """Tokenizes chat records and masks prompt tokens to -100 (assistant-only loss)."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        max_seq_len: int = 1024,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples: List[Dict[str, List[int]]] = []

        for rec in tqdm(records, desc="Tokenizing SFT"):
            messages = rec["messages"]
            if len(messages) < 2 or messages[-1]["role"] != "assistant":
                continue

            prompt_msgs = messages[:-1]
            assistant_content = messages[-1]["content"]
            prompt_text = _apply_chat_template_safe(
                tokenizer, prompt_msgs, add_generation_prompt=True
            )
            eos = tokenizer.eos_token or ""
            answer_text = f"{assistant_content}{eos}\n"

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
            full_ids = prompt_ids + answer_ids

            if len(full_ids) > max_seq_len:
                if len(prompt_ids) >= max_seq_len - 4:
                    continue
                full_ids = full_ids[:max_seq_len]

            n_prompt = min(len(prompt_ids), len(full_ids))
            labels = [-100] * n_prompt + full_ids[n_prompt:]

            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.samples[idx]


class DynamicPadCollator:
    """Right-pads variable-length tokenized SFT samples in a batch."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _freeze_vision_modules(model: PreTrainedModel) -> int:
    """Freeze vision encoder parameters for text-only SFT on multimodal backbones (e.g. Qwen3.5)."""
    frozen = 0
    for name, param in model.named_parameters():
        if any(tok in name.lower() for tok in ("visual", "vision_tower", "vision_model", "vision_encoder")):
            param.requires_grad = False
            frozen += param.numel()
    return frozen


def load_model_and_tokenizer(
    model_id_or_path: str = DEFAULT_MODEL_ID,
    use_lora: bool = False,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    for_inference: bool = False,
    freeze_vision_encoder: bool = True,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load Qwen3 / Qwen3.5 (or a fine-tuned checkpoint / LoRA adapter) with optimal dtype."""
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if for_inference:
        tokenizer.padding_side = "left"

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = (
        torch.bfloat16
        if use_bf16
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "device_map": "auto" if torch.cuda.is_available() else None,
        "trust_remote_code": True,
    }

    # Try AutoModelForCausalLM first; fall back to multimodal LM loaders for Qwen3.5 / Gemma4
    model = None
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id_or_path, **load_kwargs)
    except ValueError:
        import transformers

        for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
            cls = getattr(transformers, cls_name, None)
            if cls is not None:
                try:
                    model = cls.from_pretrained(model_id_or_path, **load_kwargs)
                    break
                except Exception:
                    continue
        if model is None:
            raise

    if freeze_vision_encoder and not for_inference:
        n_frozen = _freeze_vision_modules(model)
        if n_frozen > 0:
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(
                f"Frozen vision encoder ({n_frozen/1e6:.1f}M params). "
                f"Trainable language backbone: {trainable/1e6:.1f}M / {total/1e6:.1f}M params."
            )

    if use_lora and not for_inference:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    return model, tokenizer


def train_sve_ascii(
    train_records: Sequence[Dict[str, Any]],
    cfg: TrainConfig,
    eval_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> Path:
    """Run unified SVE-ASCII fine-tuning on Qwen3 / Qwen3.5 and save the final model."""
    model, tokenizer = load_model_and_tokenizer(
        model_id_or_path=cfg.model_id,
        use_lora=cfg.use_lora,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        for_inference=False,
        freeze_vision_encoder=cfg.freeze_vision_encoder,
    )

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    train_ds = SveAsciiSFTDataset(train_records, tokenizer, max_seq_len=cfg.max_seq_len)
    eval_ds = (
        SveAsciiSFTDataset(eval_records, tokenizer, max_seq_len=cfg.max_seq_len)
        if eval_records
        else None
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    steps_per_epoch = max(
        1,
        len(train_ds)
        // max(1, cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps),
    )
    total_steps = max(1, int(steps_per_epoch * cfg.num_train_epochs))
    warmup_steps = int(total_steps * cfg.warmup_ratio) if cfg.warmup_ratio > 0 else 0

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        save_strategy=cfg.save_strategy,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        eval_strategy="epoch" if eval_ds is not None else "no",
        bf16=use_bf16,
        fp16=use_fp16,
        optim=cfg.optim,
        report_to=cfg.report_to,
        run_name=cfg.run_name,
        seed=cfg.seed,
        dataloader_pin_memory=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DynamicPadCollator(tokenizer.pad_token_id),
    )

    resume_ckpt = None
    if cfg.auto_resume and Path(cfg.output_dir).exists():
        ckpts = sorted(
            Path(cfg.output_dir).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            print(f"Resuming training from checkpoint: {resume_ckpt}")

    trainer.train(resume_from_checkpoint=resume_ckpt)

    final_dir = Path(cfg.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    return final_dir


@torch.inference_mode()
def generate_predictions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[Dict[str, Any]],
    batch_size: int = 8,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 20,
    repetition_penalty: float = 1.0,
) -> List[Dict[str, Any]]:
    """Run batched inference on benchmark records with Qwen3 non-thinking mode."""
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = next(model.parameters()).device
    results: List[Dict[str, Any]] = []

    do_sample = temperature > 0.0
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
        gen_kwargs["top_k"] = top_k
    if repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty

    for start in tqdm(range(0, len(records), batch_size), desc="Generating"):
        batch = records[start : start + batch_size]
        prompts = [
            _apply_chat_template_safe(
                tokenizer, rec["messages"], add_generation_prompt=True
            )
            for rec in batch
        ]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(device)

        input_len = inputs["input_ids"].shape[1]
        outputs = model.generate(**inputs, **gen_kwargs)
        gen_tokens = outputs[:, input_len:]
        decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

        for rec, pred_text in zip(batch, decoded):
            out_rec = dict(rec)
            out_rec["raw_output"] = pred_text.strip()
            results.append(out_rec)

    return results
