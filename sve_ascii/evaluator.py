"""SVE-ASCII Evaluation Suite (Section 4.1 & Appendix C).

Provides two complementary evaluation tiers:
1. Offline / Zero-API Metrics:
   - Generation: format compliance (<art> tags), non-empty rate, structural stability,
     degeneration/loop detection, character efficiency, aspect-ratio sanity.
   - Understanding Task II (Category Selection): exact & normalized option accuracy.
   - Understanding Task I (Direct Understanding): normalized token-F1 & keyword match.
2. Paper-Faithful VLM-as-Judge (Appendix C.1 & C.2):
   - Generation: renders ASCII art to PNG + sends raw text to VLM judge ->
     SA, IF, SC, SL, CE, and Weighted Composite Score (0.25/0.35/0.15/0.15/0.10).
   - Understanding Task I & II: LLM semantic equivalence judge -> Binary Accuracy (%).
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

from sve_ascii.prompts import (
    COMPOSITE_WEIGHTS,
    JUDGE_GEN_PROMPT_TEMPLATE,
    JUDGE_UND_PROMPT_TEMPLATE,
    compute_composite_score,
    extract_art,
    strip_thinking,
)
from sve_ascii.render import render_ascii_to_image
from sve_ascii.seed_and_evolve import MultimodalClient


# ---------------------------------------------------------------------------
# Offline Heuristic Metrics (Zero API Cost)
# ---------------------------------------------------------------------------


def _detect_repetition_loop(lines: List[str]) -> bool:
    """Detect degenerate infinite-loop generations (e.g., Kimi K2 failure mode in Sec 4.3)."""
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    if len(non_empty) < 6:
        return False
    counts = Counter(non_empty)
    most_common_freq = counts.most_common(1)[0][1]
    if most_common_freq / len(non_empty) >= 0.55 and most_common_freq >= 5:
        return True
    # Also check consecutive identical lines
    streak = 1
    for i in range(1, len(non_empty)):
        if non_empty[i] == non_empty[i - 1]:
            streak += 1
            if streak >= 5:
                return True
        else:
            streak = 1
    return False


def evaluate_generation_offline_single(raw_output: str) -> Dict[str, Any]:
    """Compute reference-free offline quality diagnostics for one generated ASCII art."""
    art, has_art_tags = extract_art(raw_output)
    lines = [ln.rstrip() for ln in art.split("\n")]
    non_empty_lines = [ln for ln in lines if ln.strip()]

    is_empty = len(non_empty_lines) == 0
    height = len(non_empty_lines)
    width = max((len(ln) for ln in non_empty_lines), default=0)
    non_space_chars = [ch for ln in non_empty_lines for ch in ln if not ch.isspace()]

    has_loop = _detect_repetition_loop(non_empty_lines)
    unique_chars = len(set(non_space_chars))

    # Character efficiency proxy: penalizes empty outputs, loops, and solid character blocks
    area = max(1, width * height)
    fill_ratio = len(non_space_chars) / area
    clean_density = 1.0 if (0.05 <= fill_ratio <= 0.70 and not has_loop and not is_empty) else 0.0

    # Structural sanity: multi-line, bounded width/height, >= 3 distinct glyphs
    structural_ok = (
        not is_empty
        and not has_loop
        and 2 <= height <= 45
        and 3 <= width <= 90
        and unique_chars >= 3
    )

    return {
        "extracted_art": art,
        "format_ok": float(has_art_tags),
        "non_empty": float(not is_empty),
        "no_loop": float(not has_loop),
        "structural_ok": float(structural_ok),
        "clean_density": float(clean_density),
        "width": width,
        "height": height,
        "unique_chars": unique_chars,
    }


def evaluate_generation_offline(predictions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate offline generation diagnostics over a list of prediction dicts.

    Each item must contain `"raw_output"` (or `"prediction"`).
    """
    per_sample = [
        evaluate_generation_offline_single(
            item.get("raw_output", item.get("prediction", ""))
        )
        for item in predictions
    ]
    n = max(1, len(per_sample))
    summary = {
        "n": len(per_sample),
        "format_compliance": round(sum(x["format_ok"] for x in per_sample) / n, 4),
        "non_empty_rate": round(sum(x["non_empty"] for x in per_sample) / n, 4),
        "no_loop_rate": round(sum(x["no_loop"] for x in per_sample) / n, 4),
        "structural_ok_rate": round(sum(x["structural_ok"] for x in per_sample) / n, 4),
        "clean_density_rate": round(sum(x["clean_density"] for x in per_sample) / n, 4),
        "avg_width": round(sum(x["width"] for x in per_sample) / n, 1),
        "avg_height": round(sum(x["height"] for x in per_sample) / n, 1),
    }
    return {"summary": summary, "per_sample": per_sample}


def _normalize_text(text: str) -> str:
    text = strip_thinking(text).lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text)


def _content_tokens(text: str) -> set[str]:
    stopwords = {
        "a", "an", "the", "of", "in", "on", "at", "to", "is", "are", "this", "that",
        "ascii", "art", "drawing", "illustration", "depicts", "depicting", "shows",
        "showing", "simple", "image", "picture", "representation",
    }
    return {tok for tok in _normalize_text(text).split() if tok and tok not in stopwords}


def evaluate_understanding_select_offline(
    predictions: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate Category Selection (Task II) using exact & option-matched accuracy."""
    per_sample = []
    correct = 0
    for item in predictions:
        raw_pred = item.get("raw_output", item.get("prediction", ""))
        pred_norm = _normalize_text(raw_pred)
        gt_norm = _normalize_text(item["ground_truth"])
        options = item.get("options", [])

        # Exact match first
        is_correct = pred_norm == gt_norm
        if not is_correct and options:
            # Check if exactly one option appears in the model's response
            matched = [opt for opt in options if _normalize_text(opt) in pred_norm]
            if len(matched) == 1 and _normalize_text(matched[0]) == gt_norm:
                is_correct = True

        correct += int(is_correct)
        per_sample.append(
            {
                "id": item.get("id"),
                "ground_truth": item["ground_truth"],
                "prediction": strip_thinking(raw_pred),
                "is_correct": bool(is_correct),
            }
        )

    acc = round(100.0 * correct / max(1, len(per_sample)), 2)
    return {
        "summary": {"n": len(per_sample), "accuracy_pct": acc},
        "per_sample": per_sample,
    }


def evaluate_understanding_direct_offline(
    predictions: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Offline proxy for Direct Understanding (Task I) via content-token F1 & keyword overlap."""
    per_sample = []
    f1_sum = 0.0
    hits = 0

    for item in predictions:
        raw_pred = item.get("raw_output", item.get("prediction", ""))
        gt_tokens = _content_tokens(item["ground_truth"])
        cat_tokens = _content_tokens(item.get("category", ""))
        target_tokens = gt_tokens | cat_tokens
        pred_tokens = _content_tokens(raw_pred)

        overlap = len(pred_tokens & target_tokens)
        if overlap > 0 and pred_tokens and target_tokens:
            prec = overlap / len(pred_tokens)
            rec = overlap / len(target_tokens)
            f1 = 2 * prec * rec / (prec + rec)
        else:
            f1 = 0.0

        # Proxy binary hit: category keyword or >= 50% of ground-truth content tokens appear
        cat_hit = bool(cat_tokens and cat_tokens.issubset(pred_tokens))
        gt_hit = bool(gt_tokens and (len(pred_tokens & gt_tokens) / len(gt_tokens) >= 0.5))
        is_hit = cat_hit or gt_hit

        f1_sum += f1
        hits += int(is_hit)
        per_sample.append(
            {
                "id": item.get("id"),
                "ground_truth": item["ground_truth"],
                "prediction": strip_thinking(raw_pred),
                "token_f1": round(f1, 4),
                "proxy_correct": bool(is_hit),
            }
        )

    n = max(1, len(per_sample))
    return {
        "summary": {
            "n": len(per_sample),
            "avg_token_f1": round(f1_sum / n, 4),
            "proxy_accuracy_pct": round(100.0 * hits / n, 2),
        },
        "per_sample": per_sample,
    }


# ---------------------------------------------------------------------------
# Paper-Faithful VLM-as-Judge (Appendix C.1 & C.2)
# ---------------------------------------------------------------------------


def _tqdm(iterable, **kwargs):
    try:
        from tqdm.auto import tqdm

        return tqdm(iterable, **kwargs)
    except ImportError:
        return iterable


def evaluate_generation_vlm_judge(
    predictions: Sequence[Dict[str, Any]],
    judge_client: MultimodalClient,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Score generated ASCII art with a VLM judge across SA, IF, SC, SL, CE & Comp."""
    items = list(predictions[:max_samples] if max_samples else predictions)
    per_sample: List[Dict[str, Any]] = []

    for item in _tqdm(items, desc="VLM Judge (Gen)"):
        raw_pred = item.get("raw_output", item.get("prediction", ""))
        art, _ = extract_art(raw_pred)
        instruction = item["instruction"]

        if not art.strip():
            scores = {k: 0.0 for k in COMPOSITE_WEIGHTS}
            scores["Comp"] = 0.0
            scores["reasoning"] = "Empty generation."
        else:
            img = render_ascii_to_image(art)
            prompt = JUDGE_GEN_PROMPT_TEMPLATE.format(
                instruction=instruction,
                ascii_art=art,
            )
            result = judge_client.generate_json(prompt, images=[img])
            scores = {
                k: max(0.0, min(1.0, float(result.get(k, 0.0))))
                for k in COMPOSITE_WEIGHTS
            }
            scores["Comp"] = compute_composite_score(scores)
            scores["reasoning"] = str(result.get("reasoning", ""))

        per_sample.append(
            {
                "id": item.get("id"),
                "instruction": instruction,
                "extracted_art": art,
                **scores,
            }
        )

    n = max(1, len(per_sample))
    summary = {
        "n": len(per_sample),
        "SA": round(sum(x["SA"] for x in per_sample) / n, 4),
        "IF": round(sum(x["IF"] for x in per_sample) / n, 4),
        "SC": round(sum(x["SC"] for x in per_sample) / n, 4),
        "SL": round(sum(x["SL"] for x in per_sample) / n, 4),
        "CE": round(sum(x["CE"] for x in per_sample) / n, 4),
        "Comp": round(sum(x["Comp"] for x in per_sample) / n, 4),
    }
    return {"summary": summary, "per_sample": per_sample}


def evaluate_understanding_llm_judge(
    predictions: Sequence[Dict[str, Any]],
    judge_client: MultimodalClient,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Score Understanding (Task I or II) with the Appendix C.2 semantic equivalence judge."""
    items = list(predictions[:max_samples] if max_samples else predictions)
    per_sample: List[Dict[str, Any]] = []
    correct = 0

    for item in _tqdm(items, desc="LLM Judge (Und)"):
        raw_pred = strip_thinking(item.get("raw_output", item.get("prediction", "")))
        gt = item["ground_truth"]
        prompt = JUDGE_UND_PROMPT_TEMPLATE.format(
            ground_truth=gt,
            model_output=raw_pred,
        )
        result = judge_client.generate_json(prompt, images=[])
        is_correct = bool(result.get("is_correct", False))
        correct += int(is_correct)
        per_sample.append(
            {
                "id": item.get("id"),
                "ground_truth": gt,
                "prediction": raw_pred,
                "is_correct": is_correct,
                "confidence": float(result.get("confidence", 0.0)),
                "reasoning": str(result.get("reasoning", "")),
            }
        )

    acc = round(100.0 * correct / max(1, len(per_sample)), 2)
    return {
        "summary": {"n": len(per_sample), "accuracy_pct": acc},
        "per_sample": per_sample,
    }
