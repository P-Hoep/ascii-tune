"""Multithreaded DeepSeek-Flash visual captioning & quality filtering (Section 3.1).

Renders each 2D ASCII art piece to PNG and sends BOTH the rendered image and raw text
to `deepseek-flash` (api.deepseek.com, thinking disabled) in parallel threads to extract:
- `description`: rich 6-18 word visual description (pose, orientation, details)
- `category`: clean fine-grained label
- `super_category`: one of the paper's 8 canonical categories (Figure 2)
- `quality_score`: 1..5 visual clarity & craft score (filters out broken/noisy art)
- `rigidity`: "sensitive" (organic/animals) | "insensitive" (rigid objects/vehicles)
- `orientation`: "left" | "right" | "front" | "none" (enables exact mirror caption flips)
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from sve_ascii.dataset import AsciiSample, _tqdm, load_jsonl
from sve_ascii.render import render_ascii_to_image
from sve_ascii.seed_and_evolve import MultimodalClient

CANONICAL_SUPER_CATEGORIES = (
    "Animals",
    "Characters",
    "Nature",
    "Symbols",
    "Vehicles",
    "Objects",
    "Scenes",
    "Others",
)

CAPTION_AND_SCORE_PROMPT = """You are an expert ASCII art curator building a high-quality symbolic visual dataset.
Inspect BOTH the rendered PNG image AND the raw ASCII text below.

Hint Category: {category}
Hint Description: {description}
Raw ASCII Art:
<art>
{ascii_art}
</art>

Return a JSON object with:
1. "description": A concise, accurate 6-18 word natural-language visual description of what is drawn (include pose, direction like "facing left" or "facing right" if clear, and key visual details; NEVER include artist names or initials).
2. "category": Clean singular noun label (e.g., "Cat", "Sailboat", "Alarm Clock", "Dragon").
3. "super_category": Must be EXACTLY one of: ["Animals", "Characters", "Nature", "Symbols", "Vehicles", "Objects", "Scenes", "Others"].
4. "quality_score": Integer 1 to 5:
   - 1: unreadable noise, corrupted layout, or plain text banner with no drawing
   - 2: very messy or barely recognizable
   - 3: recognizable, decent structure
   - 4: clean, well-proportioned, expressive line art
   - 5: crisp, iconic, high-craft ASCII art
5. "rigidity": "sensitive" (organic animals/characters tightly coupled to outline) or "insensitive" (rigid objects, vehicles, buildings, geometric symbols).
6. "orientation": "left", "right", "front", or "none" (primary horizontal facing direction of the subject).

Output JSON ONLY:
{{
  "description": "<6-18 word visual description>",
  "category": "<Clean Category>",
  "super_category": "<One of 8 canonical super-categories>",
  "quality_score": <int 1-5>,
  "rigidity": "sensitive" | "insensitive",
  "orientation": "left" | "right" | "front" | "none"
}}"""


@dataclass
class CuratedSample:
    """Enriched ASCII art sample with VLM-verified caption, quality score, and metadata."""

    id: str
    ascii_art: str
    category: str
    super_category: str
    description: str
    width: int
    height: int
    scale_bucket: str
    quality_score: int
    rigidity: str
    orientation: str
    augmentation: str  # "original" | "mirror" | "framed" | "palette_swap" | "seed_and_evolve:*"
    source: str


def get_scale_bucket(height: int) -> str:
    """Match the paper's Figure 2 height buckets."""
    if height <= 1:
        return "1D"
    if height <= 10:
        return "<=10"
    if height <= 20:
        return "<=20"
    if height <= 30:
        return "<=30"
    if height <= 50:
        return "<=50"
    return ">50"


def _normalize_super_category(val: str) -> str:
    v = (val or "").strip().lower()
    for canon in CANONICAL_SUPER_CATEGORIES:
        if canon.lower() == v:
            return canon
    return "Others"


def caption_and_filter_samples(
    samples: Sequence[AsciiSample],
    cache_path: Path,
    api_key: Optional[str] = None,
    provider: str = "deepseek",
    model: str = "deepseek-flash",
    enable_thinking: bool = False,
    max_workers: int = 12,
    min_quality: int = 3,
    limit: Optional[int] = None,
) -> List[CuratedSample]:
    """Multithreaded VLM visual captioning & quality filtering with resume-safe JSONL cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing cached results for instant resume
    cached: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        for row in load_jsonl(cache_path):
            cached[row["id"]] = row

    target_samples = list(samples[:limit] if limit is not None else samples)
    missing = [s for s in target_samples if s.id not in cached]
    print(
        f"Visual captioning ({model}): {len(cached)} cached, "
        f"{len(missing)} remaining (workers={max_workers})."
    )

    if missing:
        client = MultimodalClient(
            provider=provider,
            model=model,
            api_key=api_key,
            temperature=0.2,
            enable_thinking=enable_thinking,
        )
        write_lock = threading.Lock()

        def _process_one(sample: AsciiSample) -> Dict[str, Any]:
            img = render_ascii_to_image(sample.ascii_art, font_size=16, padding=14)
            prompt = CAPTION_AND_SCORE_PROMPT.format(
                category=sample.category,
                description=sample.description,
                ascii_art=sample.ascii_art,
            )
            res = client.generate_json(prompt, images=[img])
            q = int(round(float(res.get("quality_score", 3))))
            q = max(1, min(5, q))
            orient = str(res.get("orientation", "none")).strip().lower()
            if orient not in {"left", "right", "front", "none"}:
                orient = "none"
            rig = str(res.get("rigidity", "sensitive")).strip().lower()
            if rig not in {"sensitive", "insensitive"}:
                rig = "sensitive"
            return {
                "id": sample.id,
                "description": str(res.get("description") or sample.description).strip().rstrip("."),
                "category": str(res.get("category") or sample.category).strip().title(),
                "super_category": _normalize_super_category(str(res.get("super_category", ""))),
                "quality_score": q,
                "rigidity": rig,
                "orientation": orient,
            }

        with cache_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(
            max_workers=max_workers
        ) as ex:
            futures = {ex.submit(_process_one, s): s for s in missing}
            pbar = _tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Captioning ({model})",
            )
            errors = 0
            for fut in pbar:
                sample = futures[fut]
                try:
                    meta = fut.result()
                    with write_lock:
                        cached[sample.id] = meta
                        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
                        f.flush()
                except Exception:
                    errors += 1
                if hasattr(pbar, "set_postfix"):
                    pbar.set_postfix(done=len(cached), err=errors)

    curated: List[CuratedSample] = []
    dropped = 0
    for s in target_samples:
        meta = cached.get(s.id)
        if not meta:
            continue
        if int(meta.get("quality_score", 0)) < min_quality:
            dropped += 1
            continue
        curated.append(
            CuratedSample(
                id=s.id,
                ascii_art=s.ascii_art,
                category=meta["category"],
                super_category=meta["super_category"],
                description=meta["description"],
                width=s.width,
                height=s.height,
                scale_bucket=get_scale_bucket(s.height),
                quality_score=int(meta["quality_score"]),
                rigidity=meta["rigidity"],
                orientation=meta["orientation"],
                augmentation="original",
                source=s.source,
            )
        )

    print(
        f"Captioning complete: kept {len(curated)} samples (quality >= {min_quality}), "
        f"filtered out {dropped} low-quality samples."
    )
    return curated
