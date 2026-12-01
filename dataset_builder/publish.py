"""Split, format, generate Dataset Card, and publish SVE-ASCII dataset to Hugging Face Hub."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from dataset_builder.captioner import CuratedSample


def split_curated_dataset(
    originals: Sequence[CuratedSample],
    unseen_category_ratio: float = 0.12,
    eval_size: int = 100,
    seed: int = 42,
) -> Dict[str, List[CuratedSample]]:
    """Split original curated samples cleanly BEFORE augmentation (zero train/eval leakage!)."""
    rng = random.Random(seed)
    by_cat: Dict[str, List[CuratedSample]] = defaultdict(list)
    for s in originals:
        by_cat[s.category].append(s)

    categories = sorted(by_cat.keys())
    rng.shuffle(categories)
    n_unseen = max(1, int(len(categories) * unseen_category_ratio))
    unseen_cats = set(categories[:n_unseen])

    unseen_pool: List[CuratedSample] = []
    seen_pool: List[CuratedSample] = []
    for cat, items in by_cat.items():
        if cat in unseen_cats:
            unseen_pool.extend(items)
        else:
            seen_pool.extend(items)

    rng.shuffle(unseen_pool)
    rng.shuffle(seen_pool)

    eval_und_unseen = unseen_pool[: min(eval_size, len(unseen_pool))]

    seen_counts = Counter(s.category for s in seen_pool)
    eval_und_seen: List[CuratedSample] = []
    train_originals: List[CuratedSample] = []
    held: Counter = Counter()

    for s in seen_pool:
        if len(eval_und_seen) < eval_size and (seen_counts[s.category] - held[s.category] > 1):
            eval_und_seen.append(s)
            held[s.category] += 1
        else:
            train_originals.append(s)

    recall_pool = list(train_originals)
    rng.shuffle(recall_pool)
    eval_gen_recall = recall_pool[: min(eval_size, len(recall_pool))]

    gen_pool = list(unseen_pool) + list(eval_und_seen)
    rng.shuffle(gen_pool)
    eval_gen_generalization = gen_pool[: min(eval_size, len(gen_pool))]

    return {
        "train_originals": train_originals,
        "eval_gen_recall": eval_gen_recall,
        "eval_gen_generalization": eval_gen_generalization,
        "eval_und_seen": eval_und_seen,
        "eval_und_unseen": eval_und_unseen,
    }


def generate_dataset_card(
    repo_id: str,
    train_rows: Sequence[CuratedSample],
    splits: Dict[str, Sequence[CuratedSample]],
) -> str:
    """Generate a clean Hugging Face Dataset Card (README.md) with stats & license info."""
    super_counts = Counter(s.super_category for s in train_rows)
    aug_counts = Counter(s.augmentation for s in train_rows)
    scale_counts = Counter(s.scale_bucket for s in train_rows)

    super_table = "\n".join(f"| {k} | {v} |" for k, v in super_counts.most_common())
    aug_table = "\n".join(f"| `{k}` | {v} |" for k, v in aug_counts.most_common())
    scale_table = "\n".join(f"| `{k}` | {v} |" for k, v in scale_counts.most_common())

    return f"""---
license: cc-by-nc-4.0
task_categories:
  - text-generation
  - text-classification
language:
  - en
tags:
  - ascii-art
  - symbolic-visual-expression
  - sve-ascii
  - instruction-tuning
pretty_name: SVE-ASCII 2D Curated Dataset
---

# {repo_id}

A curated, richly-captioned **2D human-drawn ASCII line-art** dataset built following the methodology of **SVE-ASCII** (*"Unlocking the Latent Canvas: Eliciting and Benchmarking Symbolic Visual Expression in LLMs"*, arXiv:2603.14505).

## Splits

| Split | Rows | Unique Categories |
| :--- | :---: | :---: |
| `train` | {len(train_rows)} | {len({s.category for s in train_rows})} |
| `eval_gen_recall` | {len(splits['eval_gen_recall'])} | {len({s.category for s in splits['eval_gen_recall']})} |
| `eval_gen_generalization` | {len(splits['eval_gen_generalization'])} | {len({s.category for s in splits['eval_gen_generalization']})} |
| `eval_und_seen` | {len(splits['eval_und_seen'])} | {len({s.category for s in splits['eval_und_seen']})} |
| `eval_und_unseen` | {len(splits['eval_und_unseen'])} | {len({s.category for s in splits['eval_und_unseen']})} |

## Construction Pipeline
1. **Multi-source 2D human line-art ingestion:** Merged `ASCIIEval/ASCIIEval` (`structure` only), `ASCIIEval/ASCIITune`, `KerryLuo/ASCIIBench`, `apehex/ascii-art` (`asciiart`), and `Thufail/Ascii-Art-Animals` with artist-signature stripping and deduplication.
2. **Multimodal visual captioning & quality filtering:** Rendered every piece to PNG and scored/captioned with `deepseek-flash` (6–18 word descriptions including pose & orientation, 8 canonical super-categories, quality score 1–5).
3. **Lossless deterministic augmentations (train split only):** Exact horizontal mirroring with directional glyph swaps & caption direction flipping, compositional border framing, and safe non-contour palette swaps (+ optional Seed-and-Evolve variants).

## Train Split Distribution

### Super-Categories
| Super-Category | Count |
| :--- | :---: |
{super_table}

### Augmentations
| Type | Count |
| :--- | :---: |
{aug_table}

### Height Scale Buckets
| Bucket | Count |
| :--- | :---: |
{scale_table}

## Quick Usage
```python
from datasets import load_dataset

ds = load_dataset("{repo_id}")
print(ds["train"][0]["description"])
print(ds["train"][0]["ascii_art"])
```
"""


def build_and_push_hf_dataset(
    repo_id: str,
    train_samples: Sequence[CuratedSample],
    eval_splits: Dict[str, Sequence[CuratedSample]],
    hf_token: Optional[str] = None,
    private: bool = False,
    local_export_dir: Optional[Path] = None,
    push: bool = True,
):
    """Build a Hugging Face DatasetDict, optionally save Parquet locally, and push to Hub."""
    from datasets import Dataset, DatasetDict
    from huggingface_hub import HfApi

    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list([asdict(s) for s in train_samples]),
            "eval_gen_recall": Dataset.from_list([asdict(s) for s in eval_splits["eval_gen_recall"]]),
            "eval_gen_generalization": Dataset.from_list(
                [asdict(s) for s in eval_splits["eval_gen_generalization"]]
            ),
            "eval_und_seen": Dataset.from_list([asdict(s) for s in eval_splits["eval_und_seen"]]),
            "eval_und_unseen": Dataset.from_list([asdict(s) for s in eval_splits["eval_und_unseen"]]),
        }
    )

    card = generate_dataset_card(repo_id, train_samples, eval_splits)

    if local_export_dir is not None:
        local_export_dir.mkdir(parents=True, exist_ok=True)
        for split_name, split_ds in ds_dict.items():
            split_ds.to_parquet(str(local_export_dir / f"{split_name}.parquet"))
        (local_export_dir / "README.md").write_text(card, encoding="utf-8")
        print(f"Exported Parquet splits + README.md to {local_export_dir}")

    if push:
        if not hf_token:
            raise ValueError("Provide hf_token (or set HF_TOKEN) to push to Hugging Face Hub.")
        ds_dict.push_to_hub(repo_id, token=hf_token, private=private)
        api = HfApi(token=hf_token)
        api.upload_file(
            path_or_fileobj=card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
        )
        print(f"Published dataset + Dataset Card to https://huggingface.co/datasets/{repo_id}")

    return ds_dict
