"""Dataset loading, cleaning, filtering, and SVE-ASCII bidirectional formatting.

Supports two verified public human-drawn ASCII art sources (no synthetic bitmap noise):
1. Hugging Face `apehex/ascii-art` (config `asciiart`, ~5.3k human-drawn pieces from asciiart.eu)
2. GitHub `KerryLuo/ASCIIBench` (`final_dataset.jsonl`, ~5.1k class-labeled human-drawn pieces)

Constructs:
- Unified Bidirectional SFT dataset (Generation + Direct Understanding + optional Category Selection)
- ASCIIArt-Bench-style evaluation splits:
  - Generation Recall Subset (in-distribution instructions)
  - Generation Generalization Subset (unseen categories + compositional/perturbation prompts)
  - Understanding Seen Subset (unseen art instances from seen categories)
  - Understanding Unseen Subset (art instances from completely held-out unseen categories)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import urllib.request

from sve_ascii.prompts import (
    format_generation_messages,
    format_understanding_direct_messages,
    format_understanding_select_messages,
)

ASCIIBENCH_RAW_URL = (
    "https://raw.githubusercontent.com/KerryLuo/ASCIIBench/main/final_dataset.jsonl"
)

# Regexes to detect captions that are purely artist attributions rather than descriptions
_ATTRIBUTION_ONLY_RE = re.compile(
    r"^(?:art\s+by|by|drawn\s+by|created\s+by|ascii\s+by|credit:?)\s+.+$",
    re.IGNORECASE,
)
_TRAILING_BY_RE = re.compile(r"\s+by\s+[A-Za-z0-9._\-\s]{2,40}$", re.IGNORECASE)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Diverse natural-language instruction wrappers for Generation training
_GEN_PROMPT_TEMPLATES = [
    "Draw an ASCII art of {desc}.",
    "Generate an ASCII art representation of {desc}.",
    "Create ASCII art depicting {desc}.",
    "{desc_cap}.",
    "Make a simple ASCII drawing of {desc}.",
]

# Generalization perturbation templates (used to test Instruction Faithfulness)
_PERTURBATION_TEMPLATES = [
    "Draw an ASCII art of {desc} and add a small star (*) above it.",
    "Generate an ASCII art of {desc} framed inside a simple border.",
    "Draw a compact ASCII art of {desc}.",
    "Create an ASCII art of {desc} facing left.",
    "Draw an ASCII art of {desc} with waves (~~~) underneath it.",
]


@dataclass
class AsciiSample:
    """Canonical representation of a cleaned ASCII art instance."""

    id: str
    ascii_art: str
    category: str
    super_category: str
    description: str
    width: int
    height: int
    source: str

    @property
    def area(self) -> int:
        return self.width * self.height


def clean_ascii_art(raw: str) -> str:
    """Normalize line endings, strip ANSI codes, crop blank top/bottom lines and common left margin."""
    text = _ANSI_ESCAPE_RE.sub("", raw or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    lines = [line.rstrip() for line in text.split("\n")]

    # Crop leading and trailing empty lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        return ""

    # Remove common leading indentation across non-empty lines
    non_empty = [line for line in lines if line.strip()]
    min_indent = min(len(line) - len(line.lstrip(" ")) for line in non_empty)
    if min_indent > 0:
        lines = [line[min_indent:] if len(line) >= min_indent else "" for line in lines]

    return "\n".join(lines)


def compute_art_dimensions(ascii_art: str) -> Tuple[int, int]:
    """Return (width, height) in characters."""
    lines = ascii_art.split("\n")
    if not lines:
        return 0, 0
    width = max(len(line) for line in lines)
    height = len(lines)
    return width, height


def is_valid_ascii_art(
    ascii_art: str,
    min_lines: int = 2,
    max_lines: int = 32,
    min_width: int = 3,
    max_width: int = 72,
    max_chars: int = 1400,
    min_non_space_chars: int = 6,
) -> bool:
    """Filter out corrupted, overly tiny, or huge ASCII art.

    Defaults keep art in the paper's sweet spot (compact symbolic line-art that fits
    cleanly within Qwen3-0.6B's sequence length and trains fast on Colab).
    """
    if not ascii_art:
        return False
    width, height = compute_art_dimensions(ascii_art)
    if height < min_lines or height > max_lines:
        return False
    if width < min_width or width > max_width:
        return False
    if len(ascii_art) > max_chars:
        return False

    non_space = [ch for ch in ascii_art if not ch.isspace()]
    if len(non_space) < min_non_space_chars:
        return False

    # Reject pure plain-text paragraphs (too high ratio of ASCII letters + spaces)
    alpha_ratio = sum(ch.isalpha() for ch in non_space) / len(non_space)
    if alpha_ratio > 0.75:
        return False

    # Reject degenerate single-character spam
    unique_ratio = len(set(non_space)) / len(non_space)
    if len(set(non_space)) < 2 or (len(non_space) > 40 and unique_ratio < 0.03):
        return False

    return True


def _clean_label(label: str) -> str:
    """Normalize a category label into clean human-readable form."""
    label = label.strip().replace("_", " ").replace("-", " ")
    label = re.sub(r"\s+", " ", label)
    return label


def _singularize_simple(word: str) -> str:
    """Lightweight singularization for common plural category names (e.g., Bears -> Bear)."""
    w = word.strip()
    lower = w.lower()
    if len(w) <= 3 or lower.endswith(("ss", "us", "is", "as")):
        return w
    if lower.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if lower.endswith(("ches", "shes", "xes", "zes")):
        return w[:-2]
    if lower.endswith("s"):
        return w[:-1]
    return w


def _build_description(caption: str, category: str, super_category: str) -> str:
    """Construct a clean natural-language description from caption & category."""
    cap = (caption or "").strip()
    cap = re.sub(r"\s+", " ", cap)

    if cap and not _ATTRIBUTION_ONLY_RE.match(cap):
        # Strip trailing "by Author Name" if present
        cleaned_cap = _TRAILING_BY_RE.sub("", cap).strip(" -–—:,.")
        if len(cleaned_cap) >= 3 and not _ATTRIBUTION_ONLY_RE.match(cleaned_cap):
            return cleaned_cap

    # Fall back to category-based description
    cat_clean = _singularize_simple(category) if category else "object"
    article = "an" if cat_clean[:1].lower() in "aeiou" else "a"
    if super_category and super_category.lower() != category.lower():
        return f"{article} {cat_clean.lower()} ({super_category.lower()})"
    return f"{article} {cat_clean.lower()}"


def _dedup_key(ascii_art: str) -> str:
    """Hash normalized ASCII art for exact & whitespace-insensitive deduplication."""
    normalized = "\n".join(line.strip() for line in ascii_art.split("\n") if line.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _tqdm(iterable, **kwargs):
    try:
        from tqdm.auto import tqdm

        return tqdm(iterable, **kwargs)
    except ImportError:
        return iterable


def load_apehex_asciiart(
    min_lines: int = 2,
    max_lines: int = 32,
    min_width: int = 3,
    max_width: int = 72,
    max_chars: int = 1400,
    min_non_space_chars: int = 6,
) -> List[AsciiSample]:
    """Load and clean the human-drawn `apehex/ascii-art` ('asciiart' config) from Hugging Face."""
    from datasets import load_dataset

    ds = load_dataset("apehex/ascii-art", "asciiart", split="train")
    samples: List[AsciiSample] = []

    for idx, row in enumerate(_tqdm(ds, desc="Filtering apehex/ascii-art")):
        art = clean_ascii_art(row.get("content", ""))
        if not is_valid_ascii_art(
            art,
            min_lines=min_lines,
            max_lines=max_lines,
            min_width=min_width,
            max_width=max_width,
            max_chars=max_chars,
            min_non_space_chars=min_non_space_chars,
        ):
            continue

        raw_labels = row.get("labels", "") or ""
        parts = [_clean_label(p) for p in raw_labels.split(",") if p.strip()]
        if not parts:
            continue

        super_cat = parts[0]
        category = _singularize_simple(parts[-1])
        desc = _build_description(row.get("caption", ""), category, super_cat)
        w, h = compute_art_dimensions(art)

        samples.append(
            AsciiSample(
                id=f"apehex_{idx}",
                ascii_art=art,
                category=category,
                super_category=super_cat,
                description=desc,
                width=w,
                height=h,
                source="apehex/ascii-art",
            )
        )
    return samples


def load_asciibench_dataset(
    url: str = ASCIIBENCH_RAW_URL,
    cache_path: Optional[str | Path] = None,
    min_lines: int = 2,
    max_lines: int = 32,
    min_width: int = 3,
    max_width: int = 72,
    max_chars: int = 1400,
    min_non_space_chars: int = 6,
) -> List[AsciiSample]:
    """Load and clean `KerryLuo/ASCIIBench` (`final_dataset.jsonl`, MIT license)."""
    raw_text: str
    if cache_path and Path(cache_path).exists():
        raw_text = Path(cache_path).read_text(encoding="utf-8")
    else:
        with urllib.request.urlopen(url, timeout=60) as resp:
            raw_text = resp.read().decode("utf-8")
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).write_text(raw_text, encoding="utf-8")

    lines = raw_text.splitlines()
    samples: List[AsciiSample] = []
    for idx, line in enumerate(_tqdm(lines, desc="Filtering ASCIIBench")):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        art = clean_ascii_art(
            row.get("ascii_art") or row.get("art") or row.get("content") or ""
        )
        if not is_valid_ascii_art(
            art,
            min_lines=min_lines,
            max_lines=max_lines,
            min_width=min_width,
            max_width=max_width,
            max_chars=max_chars,
            min_non_space_chars=min_non_space_chars,
        ):
            continue

        raw_cat = (
            row.get("class")
            or row.get("category")
            or row.get("label")
            or row.get("actual_class")
            or ""
        )
        category = _clean_label(str(raw_cat))
        if not category:
            continue
        category = _singularize_simple(category).title()
        super_cat = _clean_label(str(row.get("super_category") or row.get("group") or "General"))
        desc = _build_description(str(row.get("description") or row.get("caption") or ""), category, "")
        w, h = compute_art_dimensions(art)

        samples.append(
            AsciiSample(
                id=f"asciibench_{idx}",
                ascii_art=art,
                category=category,
                super_category=super_cat,
                description=desc,
                width=w,
                height=h,
                source="ASCIIBench",
            )
        )
    return samples


def load_asciieval_dataset(
    min_lines: int = 3,
    max_lines: int = 24,
    min_width: int = 6,
    max_width: int = 64,
    max_chars: int = 900,
    min_non_space_chars: int = 12,
    structure_only: bool = True,
) -> List[AsciiSample]:
    """Load `ASCIIEval/ASCIIEval` (3.53k signature-cleaned human ASCII art, 354 concepts)."""
    from datasets import load_dataset

    ds = load_dataset("ASCIIEval/ASCIIEval", split="test")
    samples: List[AsciiSample] = []

    for idx, row in enumerate(_tqdm(ds, desc="Filtering ASCIIEval")):
        if structure_only and row.get("style") and row.get("style") != "structure":
            continue
        art = clean_ascii_art(row.get("ascii_art") or "")
        if not is_valid_ascii_art(
            art,
            min_lines=min_lines,
            max_lines=max_lines,
            min_width=min_width,
            max_width=max_width,
            max_chars=max_chars,
            min_non_space_chars=min_non_space_chars,
        ):
            continue

        cat3 = _clean_label(str(row.get("category-3") or ""))
        cat1 = _clean_label(str(row.get("category-1") or "General"))
        if not cat3:
            continue
        category = _singularize_simple(cat3).title()
        # Use `info` only if it's a real description (not a short artist initial like "jgs" or "ejm98")
        raw_info = str(row.get("info") or "").strip()
        caption = raw_info if len(raw_info) >= 8 and " " in raw_info else ""
        desc = _build_description(caption, category, "")
        w, h = compute_art_dimensions(art)

        samples.append(
            AsciiSample(
                id=f"asciieval_{idx}",
                ascii_art=art,
                category=category,
                super_category=cat1.title(),
                description=desc,
                width=w,
                height=h,
                source="ASCIIEval",
            )
        )
    return samples


def load_asciitune_dataset(
    min_lines: int = 3,
    max_lines: int = 24,
    min_width: int = 6,
    max_width: int = 64,
    max_chars: int = 900,
    min_non_space_chars: int = 12,
) -> List[AsciiSample]:
    """Load `ASCIIEval/ASCIITune` (`train.jsonl` directly via hf_hub_download to avoid cast error)."""
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(
        repo_id="ASCIIEval/ASCIITune",
        filename="train.jsonl",
        repo_type="dataset",
    )
    raw_lines = Path(local_path).read_text(encoding="utf-8").splitlines()
    samples: List[AsciiSample] = []

    for idx, line in enumerate(_tqdm(raw_lines, desc="Filtering ASCIITune")):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        art = clean_ascii_art(row.get("ascii_art") or "")
        if not is_valid_ascii_art(
            art,
            min_lines=min_lines,
            max_lines=max_lines,
            min_width=min_width,
            max_width=max_width,
            max_chars=max_chars,
            min_non_space_chars=min_non_space_chars,
        ):
            continue

        choices = row.get("choices") or []
        labels = row.get("labels") or []
        category = ""
        if choices and labels and len(choices) == len(labels) and 1 in labels:
            category = _clean_label(str(choices[labels.index(1)]))
        if not category:
            continue
        category = _singularize_simple(category).title()
        raw_info = str(row.get("info") or "").strip()
        caption = raw_info if len(raw_info) >= 8 and " " in raw_info else ""
        desc = _build_description(caption, category, "")
        w, h = compute_art_dimensions(art)

        samples.append(
            AsciiSample(
                id=f"asciitune_{idx}",
                ascii_art=art,
                category=category,
                super_category="General",
                description=desc,
                width=w,
                height=h,
                source="ASCIITune",
            )
        )
    return samples


def deduplicate_samples(samples: Iterable[AsciiSample]) -> List[AsciiSample]:
    """Deduplicate ASCII samples by normalized art hash.

    Prefers signature-cleaned `ASCIIEval` entries first, then richer descriptions.
    """
    seen: Dict[str, AsciiSample] = {}
    for s in samples:
        key = _dedup_key(s.ascii_art)
        if key not in seen:
            seen[key] = s
            continue
        prev = seen[key]
        # Prefer ASCIIEval (artist signatures already stripped) over raw crawls
        if s.source == "ASCIIEval" and prev.source != "ASCIIEval":
            seen[key] = s
        elif prev.source != "ASCIIEval" and len(s.description) > len(prev.description):
            seen[key] = s
    return list(seen.values())


def split_train_and_benchmark(
    samples: Sequence[AsciiSample],
    unseen_category_ratio: float = 0.15,
    seen_eval_size: int = 100,
    unseen_eval_size: int = 100,
    gen_recall_size: int = 100,
    gen_generalization_size: int = 100,
    seed: int = 42,
) -> Dict[str, List[AsciiSample]]:
    """Split cleaned ASCII samples into train + ASCIIArt-Bench-style eval subsets.

    Ensures zero overlap between train and unseen-category eval, and holds out
    unseen instances of seen categories for Understanding-Seen evaluation.
    """
    rng = random.Random(seed)
    by_cat: Dict[str, List[AsciiSample]] = defaultdict(list)
    for s in samples:
        by_cat[s.category].append(s)

    categories = sorted(by_cat.keys())
    rng.shuffle(categories)

    # Reserve a fraction of categories as completely unseen
    n_unseen_cats = max(1, int(len(categories) * unseen_category_ratio))
    unseen_cats = set(categories[:n_unseen_cats])

    unseen_pool: List[AsciiSample] = []
    seen_pool: List[AsciiSample] = []
    for cat, items in by_cat.items():
        if cat in unseen_cats:
            unseen_pool.extend(items)
        else:
            seen_pool.extend(items)

    rng.shuffle(unseen_pool)
    rng.shuffle(seen_pool)

    # Understanding Unseen Subset (held-out unseen categories)
    eval_und_unseen = unseen_pool[: min(unseen_eval_size, len(unseen_pool))]

    # Hold out unseen instances of seen categories for Understanding Seen Subset
    # Prefer categories with >= 2 instances so the category remains in train
    seen_cat_counts = Counter(s.category for s in seen_pool)
    eval_und_seen: List[AsciiSample] = []
    train_samples: List[AsciiSample] = []
    held_counts: Counter = Counter()

    for s in seen_pool:
        can_hold = (
            len(eval_und_seen) < seen_eval_size
            and seen_cat_counts[s.category] - held_counts[s.category] > 1
        )
        if can_hold:
            eval_und_seen.append(s)
            held_counts[s.category] += 1
        else:
            train_samples.append(s)

    # Generation Recall Subset: sampled directly from training instructions (Section 3.2)
    recall_candidates = list(train_samples)
    rng.shuffle(recall_candidates)
    eval_gen_recall = recall_candidates[: min(gen_recall_size, len(recall_candidates))]

    # Generation Generalization Subset: unseen categories + held-out instances
    gen_pool = list(unseen_pool) + list(eval_und_seen)
    rng.shuffle(gen_pool)
    eval_gen_generalization = gen_pool[: min(gen_generalization_size, len(gen_pool))]

    return {
        "train": train_samples,
        "eval_gen_recall": eval_gen_recall,
        "eval_gen_generalization": eval_gen_generalization,
        "eval_und_seen": eval_und_seen,
        "eval_und_unseen": eval_und_unseen,
    }


def _sample_distractors(
    correct_category: str,
    all_categories: Sequence[str],
    num_options: int = 4,
    rng: Optional[random.Random] = None,
) -> List[str]:
    """Sample (num_options - 1) distractor categories and shuffle with the ground truth."""
    rng = rng or random.Random(42)
    pool = [c for c in all_categories if c.lower() != correct_category.lower()]
    k = min(num_options - 1, len(pool))
    distractors = rng.sample(pool, k)
    options = [correct_category] + distractors
    rng.shuffle(options)
    return options


def build_sft_records(
    samples: Sequence[AsciiSample],
    task_mode: str = "joint",
    include_select_in_train: bool = True,
    balance_understanding: bool = True,
    num_select_options: int = 4,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Convert AsciiSample list into SVE-ASCII chat-formatted SFT records.

    Args:
        samples: Training AsciiSample instances.
        task_mode: One of "joint", "generation_only", "understanding_only" (for Table 4 ablation).
        include_select_in_train: Whether to include Category Selection alongside Direct Understanding.
        balance_understanding: When True (default), emits 1 Understanding record per sample
            (50/50 split between Direct & Category Selection) to maintain the paper's 1:1
            Generation:Understanding ratio instead of diluting Generation to 1:2.
        num_select_options: Number of multiple-choice options for Category Selection.
        seed: Random seed for prompt template & distractor sampling.
    """
    if task_mode not in {"joint", "generation_only", "understanding_only"}:
        raise ValueError(f"Unsupported task_mode: {task_mode}")

    rng = random.Random(seed)
    all_categories = sorted({s.category for s in samples})
    records: List[Dict[str, Any]] = []

    for idx, s in enumerate(samples):
        # 1. Generation (Text -> ASCII)
        if task_mode in {"joint", "generation_only"}:
            tmpl = rng.choice(_GEN_PROMPT_TEMPLATES)
            desc = s.description
            desc_cap = desc[:1].upper() + desc[1:] if desc else desc
            instruction = tmpl.format(desc=desc, desc_cap=desc_cap)
            records.append(
                {
                    "id": f"{s.id}_gen",
                    "task": "generation",
                    "category": s.category,
                    "messages": format_generation_messages(instruction, s.ascii_art),
                }
            )

        # 2. Understanding (ASCII -> Text / Category)
        if task_mode in {"joint", "understanding_only"}:
            can_select = include_select_in_train and len(all_categories) >= num_select_options
            emit_direct = True
            emit_select = can_select

            if balance_understanding and can_select:
                # 1:1 Gen:Und ratio — alternate Direct and Category Selection 50/50
                emit_direct = (idx % 2 == 0)
                emit_select = not emit_direct

            if emit_direct:
                records.append(
                    {
                        "id": f"{s.id}_und_direct",
                        "task": "understanding_direct",
                        "category": s.category,
                        "messages": format_understanding_direct_messages(
                            s.ascii_art,
                            f"An ASCII art drawing of {s.description}.",
                        ),
                    }
                )

            if emit_select:
                options = _sample_distractors(
                    s.category, all_categories, num_options=num_select_options, rng=rng
                )
                records.append(
                    {
                        "id": f"{s.id}_und_select",
                        "task": "understanding_select",
                        "category": s.category,
                        "options": options,
                        "messages": format_understanding_select_messages(
                            s.ascii_art, options, s.category
                        ),
                    }
                )

    rng.shuffle(records)
    return records


def build_benchmark_records(
    splits: Dict[str, List[AsciiSample]],
    all_categories: Sequence[str],
    num_select_options: int = 4,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build evaluation benchmark JSONL records matching ASCIIArt-Bench (Section 3.2)."""
    rng = random.Random(seed)
    bench: Dict[str, List[Dict[str, Any]]] = {}

    # Generation Recall Subset
    bench["gen_recall"] = [
        {
            "id": s.id,
            "subset": "recall",
            "category": s.category,
            "instruction": f"Draw an ASCII art of {s.description}.",
            "reference_art": s.ascii_art,
            "messages": format_generation_messages(
                f"Draw an ASCII art of {s.description}."
            ),
        }
        for s in splits["eval_gen_recall"]
    ]

    # Generation Generalization Subset (novel/perturbed instructions on held-out concepts)
    gen_gen_records = []
    for idx, s in enumerate(splits["eval_gen_generalization"]):
        tmpl = _PERTURBATION_TEMPLATES[idx % len(_PERTURBATION_TEMPLATES)]
        instruction = tmpl.format(desc=s.description)
        gen_gen_records.append(
            {
                "id": s.id,
                "subset": "generalization",
                "category": s.category,
                "instruction": instruction,
                "reference_art": s.ascii_art,
                "messages": format_generation_messages(instruction),
            }
        )
    bench["gen_generalization"] = gen_gen_records

    # Understanding Seen & Unseen (both Direct and Category Selection on shared art)
    for split_key, out_prefix in [
        ("eval_und_seen", "und_seen"),
        ("eval_und_unseen", "und_unseen"),
    ]:
        direct_recs = []
        select_recs = []
        for s in splits[split_key]:
            direct_recs.append(
                {
                    "id": s.id,
                    "subset": out_prefix,
                    "category": s.category,
                    "ground_truth": s.description,
                    "ascii_art": s.ascii_art,
                    "messages": format_understanding_direct_messages(s.ascii_art),
                }
            )
            options = _sample_distractors(
                s.category, all_categories, num_options=num_select_options, rng=rng
            )
            select_recs.append(
                {
                    "id": s.id,
                    "subset": out_prefix,
                    "category": s.category,
                    "ground_truth": s.category,
                    "options": options,
                    "ascii_art": s.ascii_art,
                    "messages": format_understanding_select_messages(
                        s.ascii_art, options
                    ),
                }
            )
        bench[f"{out_prefix}_direct"] = direct_recs
        bench[f"{out_prefix}_select"] = select_recs

    return bench


def compute_dataset_stats(samples: Sequence[AsciiSample]) -> Dict[str, Any]:
    """Compute summary statistics matching Table 5 of the paper."""
    if not samples:
        return {"count": 0}
    widths = [s.width for s in samples]
    heights = [s.height for s in samples]
    areas = sorted(s.area for s in samples)
    mid = len(areas) // 2
    median_area = (
        areas[mid] if len(areas) % 2 == 1 else (areas[mid - 1] + areas[mid]) / 2.0
    )
    return {
        "count": len(samples),
        "unique_categories": len({s.category for s in samples}),
        "avg_width": round(sum(widths) / len(widths), 1),
        "avg_height": round(sum(heights) / len(heights), 1),
        "median_area": round(median_area, 1),
        "max_area": max(areas),
        "top_super_categories": Counter(s.super_category for s in samples).most_common(8),
    }


def save_jsonl(records: Iterable[Dict[str, Any]], path: str | Path) -> Path:
    """Write iterable of dicts to a JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_samples_jsonl(samples: Sequence[AsciiSample], path: str | Path) -> Path:
    """Serialize AsciiSample list to JSONL."""
    return save_jsonl((asdict(s) for s in samples), path)
