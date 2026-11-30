"""Tri-Modal Vision-to-ASCII Trainer for Qwen/Qwen3.5-2B (Image->ASCII + Text->ASCII + ASCII->Text).

Designed for a 40 GB / 80 GB A100:
- Uses `AutoProcessor` + `AutoModelForImageTextToText` / `AutoModelForMultimodalLM`.
- Freezes the ViT vision encoder while keeping BOTH the vision-to-language projector
  (merger) and the 2B language backbone trainable so the model learns to map visual
  silhouettes directly into clean symbolic ASCII contours.
- Masks all system/user/image prompt tokens to `-100` (assistant-only loss).
- Supports frequent step-based checkpointing to Google Drive + automatic checkpoint resume.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm.auto import tqdm
from transformers import AutoProcessor, Trainer, TrainingArguments

from sve_ascii.prompts import (
    GEN_SYSTEM_PROMPT,
    UND_DIRECT_USER_TEMPLATE,
    UND_SYSTEM_PROMPT,
    extract_art,
)

IMG2ASCII_USER_PROMPTS = [
    "Convert this image into clean, structurally accurate ASCII line art.",
    "Draw this image as symbolic ASCII art.",
    "Create an ASCII art illustration matching the subject and pose in this image.",
    "Translate the visual silhouette in this image into crisp ASCII art.",
]


@dataclass
class VLMTrainConfig:
    model_id: str = "Qwen/Qwen3.5-2B"
    output_dir: str = "outputs/sve_ascii_img2ascii_qwen3_5_2b"
    num_train_epochs: float = 5.0
    learning_rate: float = 2e-5
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    logging_steps: int = 20
    save_strategy: str = "steps"
    save_steps: int = 200
    save_total_limit: int = 3
    auto_resume: bool = True
    optim: str = "adamw_bnb_8bit"
    freeze_vit_keep_projector: bool = True
    gradient_checkpointing: bool = True
    max_image_size: int = 384
    seed: int = 42


def build_trimodal_records(
    synth_pairs: Sequence[Dict[str, Any]],
    include_text_gen: bool = True,
    include_text_und: bool = True,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build tri-modal records: Image->ASCII, Text->ASCII, and ASCII->Text."""
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []

    for row in synth_pairs:
        art = row["ascii_art"]
        desc = row.get("description") or row.get("category") or "object"
        img_path = row["image_path"]
        target_art = f"<art>\n{art}\n</art>"

        # 1. Image -> ASCII (primary vision-to-symbolic-art task)
        user_text = rng.choice(IMG2ASCII_USER_PROMPTS)
        records.append(
            {
                "id": f"{row['id']}_img2ascii",
                "task": "image_to_ascii",
                "image_path": img_path,
                "system": GEN_SYSTEM_PROMPT,
                "user_text": user_text,
                "assistant_text": target_art,
            }
        )

        # 2. Text -> ASCII (keeps pure-text generation sharp)
        if include_text_gen:
            records.append(
                {
                    "id": f"{row['id']}_txt2ascii",
                    "task": "text_to_ascii",
                    "image_path": None,
                    "system": GEN_SYSTEM_PROMPT,
                    "user_text": f"Draw an ASCII art of {desc}.",
                    "assistant_text": target_art,
                }
            )

        # 3. ASCII -> Text (mutual reinforcement understanding task)
        if include_text_und:
            records.append(
                {
                    "id": f"{row['id']}_ascii2txt",
                    "task": "ascii_to_text",
                    "image_path": None,
                    "system": UND_SYSTEM_PROMPT,
                    "user_text": UND_DIRECT_USER_TEMPLATE.format(ascii_art=art),
                    "assistant_text": f"An ASCII art drawing of {desc}.",
                }
            )

    rng.shuffle(records)
    return records


def _apply_vlm_chat_template(processor, messages: List[Dict[str, Any]], add_generation_prompt: bool) -> str:
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


class TriModalAsciiDataset(Dataset):
    """On-the-fly multimodal dataset for Qwen3.5-2B (Image->ASCII + Text->ASCII + ASCII->Text).

    Uses single-example collation (with gradient_accumulation_steps=16) so mixed image+text
    and text-only samples never hit padding or pixel_values shape mismatches.
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        processor,
        max_image_size: int = 384,
    ) -> None:
        self.records = list(records)
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.max_image_size = max_image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        image_path = rec.get("image_path")
        eos = self.tokenizer.eos_token or ""
        answer_text = f"{rec['assistant_text']}{eos}\n"

        if image_path is not None:
            img = Image.open(image_path).convert("RGB")
            img.thumbnail((self.max_image_size, self.max_image_size), Image.Resampling.LANCZOS)
            prompt_msgs = [
                {"role": "system", "content": [{"type": "text", "text": rec["system"]}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": rec["user_text"]},
                    ],
                },
            ]
            prompt_str = _apply_vlm_chat_template(
                self.processor, prompt_msgs, add_generation_prompt=True
            )
            full_str = prompt_str + answer_text

            prompt_inputs = self.processor(
                text=[prompt_str], images=[img], return_tensors="pt"
            )
            full_inputs = self.processor(
                text=[full_str], images=[img], return_tensors="pt"
            )
        else:
            prompt_msgs = [
                {"role": "system", "content": [{"type": "text", "text": rec["system"]}]},
                {"role": "user", "content": [{"type": "text", "text": rec["user_text"]}]},
            ]
            prompt_str = _apply_vlm_chat_template(
                self.processor, prompt_msgs, add_generation_prompt=True
            )
            full_str = prompt_str + answer_text

            prompt_inputs = self.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)
            full_inputs = self.tokenizer(full_str, return_tensors="pt", add_special_tokens=False)

        n_prompt = prompt_inputs["input_ids"].shape[1]
        input_ids = full_inputs["input_ids"][0]
        labels = input_ids.clone()
        labels[: min(n_prompt, labels.shape[0])] = -100

        item: Dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": full_inputs["attention_mask"][0],
            "labels": labels,
        }
        # Pass through vision tensors (pixel_values, image_grid_thw, etc.) if present
        for k, v in full_inputs.items():
            if k not in {"input_ids", "attention_mask"}:
                item[k] = v[0] if (isinstance(v, torch.Tensor) and v.ndim > 1 and v.shape[0] == 1) else v
        return item


class SingleItemVLMCollator:
    """Collator for batch_size=1 mixed image/text VLM training."""

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        assert len(features) == 1, "SingleItemVLMCollator requires per_device_train_batch_size=1."
        f = features[0]
        batch: Dict[str, torch.Tensor] = {
            "input_ids": f["input_ids"].unsqueeze(0),
            "attention_mask": f["attention_mask"].unsqueeze(0),
            "labels": f["labels"].unsqueeze(0),
        }
        for k, v in f.items():
            if k in {"input_ids", "attention_mask", "labels"}:
                continue
            if isinstance(v, torch.Tensor):
                # Keep Qwen3.5's 2D packed pixel_values / image_grid_thw shape intact
                batch[k] = v
        return batch


def load_qwen35_vlm(
    model_id_or_path: str = "Qwen/Qwen3.5-2B",
    freeze_vit_keep_projector: bool = True,
    for_inference: bool = False,
):
    """Load Qwen3.5-2B multimodal model + AutoProcessor in BF16."""
    import transformers

    processor = AutoProcessor.from_pretrained(model_id_or_path, trust_remote_code=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = (
        torch.bfloat16
        if use_bf16
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )

    model = None
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        cls = getattr(transformers, cls_name, None)
        if cls is not None:
            try:
                model = cls.from_pretrained(
                    model_id_or_path,
                    torch_dtype=dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                    trust_remote_code=True,
                )
                break
            except Exception:
                continue
    if model is None:
        raise RuntimeError(f"Could not load multimodal model {model_id_or_path}. Upgrade transformers.")

    if freeze_vit_keep_projector and not for_inference:
        frozen = 0
        for name, param in model.named_parameters():
            lname = name.lower()
            is_vision = any(tok in lname for tok in ("visual", "vision_tower", "vision_model", "vision_encoder"))
            is_projector = any(tok in lname for tok in ("merger", "projector", "connector", "aligner"))
            if is_vision and not is_projector:
                param.requires_grad = False
                frozen += param.numel()
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"Frozen ViT encoder ({frozen/1e6:.1f}M params); "
            f"training Vision Projector + Language Backbone ({trainable/1e6:.1f}M / {total/1e6:.1f}M params)."
        )

    return model, processor


def train_image_to_ascii_vlm(
    train_records: Sequence[Dict[str, Any]],
    cfg: VLMTrainConfig,
    eval_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> Path:
    """Fine-tune Qwen/Qwen3.5-2B on Image->ASCII + Text->ASCII + ASCII->Text."""
    model, processor = load_qwen35_vlm(
        model_id_or_path=cfg.model_id,
        freeze_vit_keep_projector=cfg.freeze_vit_keep_projector,
        for_inference=False,
    )

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    train_ds = TriModalAsciiDataset(train_records, processor, max_image_size=cfg.max_image_size)
    eval_ds = (
        TriModalAsciiDataset(eval_records, processor, max_image_size=cfg.max_image_size)
        if eval_records
        else None
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    steps_per_epoch = max(1, len(train_ds) // max(1, cfg.gradient_accumulation_steps))
    total_steps = max(1, int(steps_per_epoch * cfg.num_train_epochs))
    warmup_steps = int(total_steps * cfg.warmup_ratio) if cfg.warmup_ratio > 0 else 0

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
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
        report_to="none",
        seed=cfg.seed,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=SingleItemVLMCollator(),
    )

    resume_ckpt = None
    if cfg.auto_resume and Path(cfg.output_dir).exists():
        ckpts = sorted(
            Path(cfg.output_dir).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            print(f"Resuming VLM training from checkpoint: {resume_ckpt}")

    trainer.train(resume_from_checkpoint=resume_ckpt)

    final_dir = Path(cfg.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))
    return final_dir


@torch.inference_mode()
def image_to_ascii_inference(
    model,
    processor,
    image: Image.Image | str | Path,
    prompt: str = "Convert this image into clean, structurally accurate ASCII line art.",
    max_image_size: int = 384,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
) -> tuple[str, bool]:
    """Convert any PIL Image or image file path into semantic line-art ASCII."""
    model.eval()
    img = image.convert("RGB") if isinstance(image, Image.Image) else Image.open(image).convert("RGB")
    img.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)

    messages = [
        {"role": "system", "content": [{"type": "text", "text": GEN_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    prompt_str = _apply_vlm_chat_template(processor, messages, add_generation_prompt=True)
    device = next(model.parameters()).device
    inputs = processor(text=[prompt_str], images=[img], return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    tokenizer = getattr(processor, "tokenizer", processor)
    do_sample = temperature > 0.0
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)

    out = model.generate(**inputs, **gen_kwargs)
    decoded = tokenizer.decode(out[0][input_len:], skip_special_tokens=True)
    return extract_art(decoded)
