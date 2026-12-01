"""Lossless deterministic ASCII art augmentations + multithreaded Seed-and-Evolve.

1. Exact Horizontal Mirroring (`mirror_sample`):
   - Reverses lines and swaps asymmetric directional glyphs (/ <-> \\, ( <-> ), < <-> >, etc.)
   - Automatically skips art containing embedded multi-letter words (no backwards text!)
   - Flips directional phrases ("facing left" <-> "facing right") in the description
2. Compositional Border Framing (`frame_sample`):
   - Wraps art inside clean ASCII borders (+---+, .---., ┌───┐) and appends border instruction
3. Safe Texture/Accent Character Swaps (`swap_palette_sample`):
   - Swaps non-structural texture/decoration glyphs (* <-> +, ~ <-> ^, # <-> @) without
     touching contour strokes (/ \\ | - _ ( ))
4. Multithreaded Seed-and-Evolve (`run_seed_and_evolve_parallel`):
   - Runs Stages I-III in parallel threads with tqdm + resume-safe JSONL saving
"""

from __future__ import annotations

import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from dataset_builder.captioner import CuratedSample, get_scale_bucket
from sve_ascii.dataset import (
    AsciiSample,
    _tqdm,
    clean_ascii_art,
    compute_art_dimensions,
    load_jsonl,
)
from sve_ascii.seed_and_evolve import MultimodalClient, evolve_seed

# Exact horizontal mirror glyph map
_MIRROR_CHAR_MAP: Dict[str, str] = {
    "/": "\\",
    "\\": "/",
    "(": ")",
    ")": "(",
    "<": ">",
    ">": "<",
    "[": "]",
    "]": "[",
    "{": "}",
    "}": "{",
    "`": "'",
    "'": "`",
    "b": "d",
    "d": "b",
    "p": "q",
    "q": "p",
    "╱": "╲",
    "╲": "╱",
    "／": "＼",
    "＼": "／",
    "┌": "┐",
    "┐": "┌",
    "└": "┘",
    "┘": "└",
    "├": "┤",
    "┤": "├",
}

# Detect readable >=3-letter words inside ASCII art so we don't mirror text backwards
_EMBEDDED_WORD_RE = re.compile(r"[A-Za-z]{3,}")

_BORDER_STYLES = [
    ("classic", "+", "-", "+", "|", "|", "+", "-", "+"),
    ("rounded", ".", "-", ".", "|", "|", "'", "-", "'"),
    ("double", "+", "=", "+", "|", "|", "+", "=", "+"),
]

_SAFE_PALETTE_SWAPS = [
    ("*", "+"),
    ("~", "^"),
    ("#", "@"),
]


def has_embedded_text(ascii_art: str) -> bool:
    """Return True if the ASCII art contains embedded readable words (e.g., MERRY, GIFT)."""
    # Ignore repetitive texture runs like 'zzzzz' or 'mmmmm'
    for match in _EMBEDDED_WORD_RE.findall(ascii_art):
        if len(set(match.lower())) >= 3:
            return True
    return False


def mirror_ascii(ascii_art: str) -> str:
    """Horizontally mirror 2D ASCII art with exact asymmetric glyph swapping."""
    lines = ascii_art.split("\n")
    max_w = max((len(ln) for ln in lines), default=0)
    mirrored_lines: List[str] = []
    for ln in lines:
        padded = ln.ljust(max_w)
        rev = "".join(_MIRROR_CHAR_MAP.get(ch, ch) for ch in reversed(padded))
        mirrored_lines.append(rev.rstrip())
    return clean_ascii_art("\n".join(mirrored_lines))


def flip_direction_in_text(text: str) -> str:
    """Swap left <-> right directional words in a caption without double-replacing."""
    placeholder = "__DIR_TMP__"
    out = re.sub(r"\bleft\b", placeholder, text, flags=re.IGNORECASE)
    out = re.sub(r"\bright\b", "left", out, flags=re.IGNORECASE)
    out = out.replace(placeholder, "right")
    return out


def mirror_sample(sample: CuratedSample) -> Optional[CuratedSample]:
    """Create a horizontally mirrored variant if safe (no embedded text & actually asymmetric)."""
    if has_embedded_text(sample.ascii_art):
        return None
    mirrored = mirror_ascii(sample.ascii_art)
    if mirrored == sample.ascii_art:
        return None  # Perfectly symmetric already — no new info

    new_orient = sample.orientation
    if sample.orientation == "left":
        new_orient = "right"
    elif sample.orientation == "right":
        new_orient = "left"

    new_desc = flip_direction_in_text(sample.description)
    w, h = compute_art_dimensions(mirrored)
    return CuratedSample(
        id=f"{sample.id}_mirror",
        ascii_art=mirrored,
        category=sample.category,
        super_category=sample.super_category,
        description=new_desc,
        width=w,
        height=h,
        scale_bucket=get_scale_bucket(h),
        quality_score=sample.quality_score,
        rigidity=sample.rigidity,
        orientation=new_orient,
        augmentation="mirror",
        source=sample.source,
    )


def frame_sample(sample: CuratedSample, style_idx: int = 0) -> CuratedSample:
    """Wrap an ASCII art sample in a clean box frame and update its description."""
    style_name, tl, top, tr, left_c, right_c, bl, bot, br = _BORDER_STYLES[
        style_idx % len(_BORDER_STYLES)
    ]
    lines = sample.ascii_art.split("\n")
    max_w = max((len(ln) for ln in lines), default=0)
    inner_w = max_w + 2

    framed_lines = [f"{tl}{top * inner_w}{tr}"]
    for ln in lines:
        framed_lines.append(f"{left_c} {ln.ljust(max_w)} {right_c}")
    framed_lines.append(f"{bl}{bot * inner_w}{br}")
    framed = "\n".join(framed_lines)

    w, h = compute_art_dimensions(framed)
    desc = f"{sample.description.rstrip('.')}, framed inside a simple border"
    return CuratedSample(
        id=f"{sample.id}_framed_{style_name}",
        ascii_art=framed,
        category=sample.category,
        super_category=sample.super_category,
        description=desc,
        width=w,
        height=h,
        scale_bucket=get_scale_bucket(h),
        quality_score=sample.quality_score,
        rigidity=sample.rigidity,
        orientation=sample.orientation,
        augmentation=f"framed_{style_name}",
        source=sample.source,
    )


def swap_palette_sample(sample: CuratedSample, rng: random.Random) -> Optional[CuratedSample]:
    """Safely swap non-structural decorative/texture glyphs (* <-> +, ~ <-> ^, # <-> @)."""
    art = sample.ascii_art
    candidates = []
    for a, b in _SAFE_PALETTE_SWAPS:
        if a in art and b not in art:
            candidates.append((a, b))
        elif b in art and a not in art:
            candidates.append((b, a))
    if not candidates:
        return None

    src_ch, dst_ch = rng.choice(candidates)
    swapped = art.replace(src_ch, dst_ch)
    if swapped == art:
        return None

    w, h = compute_art_dimensions(swapped)
    return CuratedSample(
        id=f"{sample.id}_palette",
        ascii_art=swapped,
        category=sample.category,
        super_category=sample.super_category,
        description=sample.description,
        width=w,
        height=h,
        scale_bucket=get_scale_bucket(h),
        quality_score=sample.quality_score,
        rigidity=sample.rigidity,
        orientation=sample.orientation,
        augmentation="palette_swap",
        source=sample.source,
    )


def apply_deterministic_augmentations(
    samples: Sequence[CuratedSample],
    mirror_ratio: float = 0.75,
    frame_ratio: float = 0.15,
    palette_ratio: float = 0.15,
    seed: int = 42,
) -> List[CuratedSample]:
    """Generate lossless deterministic augmentations over a training split."""
    rng = random.Random(seed)
    augmented: List[CuratedSample] = []

    for idx, s in enumerate(_tqdm(samples, desc="Applying deterministic augmentations")):
        # 1. Exact horizontal mirror (prioritize directional or high-quality samples)
        if s.orientation in {"left", "right"} or rng.random() < mirror_ratio:
            m = mirror_sample(s)
            if m is not None:
                augmented.append(m)

        # 2. Compositional border framing
        if rng.random() < frame_ratio and s.height <= 24 and s.width <= 64:
            augmented.append(frame_sample(s, style_idx=idx))

        # 3. Safe non-contour palette diversity swap
        if rng.random() < palette_ratio:
            p = swap_palette_sample(s, rng)
            if p is not None:
                augmented.append(p)

    print(
        f"Deterministic augmentations added {len(augmented)} samples "
        f"(mirror + framed + palette_swap)."
    )
    return augmented


def run_seed_and_evolve_parallel(
    seeds: Sequence[CuratedSample],
    output_path: Path,
    api_key: Optional[str] = None,
    provider: str = "deepseek",
    model: str = "deepseek-flash",
    enable_thinking: bool = False,
    max_seeds: int = 100,
    max_workers: int = 6,
    enable_refinement: bool = True,
) -> List[CuratedSample]:
    """Multithreaded Seed-and-Evolve (Stages I-III) over top-quality seeds with resume support."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing: List[CuratedSample] = []
    done_seed_ids = set()
    if output_path.exists():
        for row in load_jsonl(output_path):
            existing.append(CuratedSample(**row))
            if "_evolve_" in row.get("id", ""):
                done_seed_ids.add(row["id"].split("_evolve_")[0])

    # Prioritize high-quality seeds (quality_score >= 4)
    ranked = sorted(seeds, key=lambda x: x.quality_score, reverse=True)
    target = [s for s in ranked[:max_seeds] if s.id not in done_seed_ids]
    print(
        f"Parallel Seed-and-Evolve ({model}): {len(existing)} already evolved, "
        f"{len(target)} seeds remaining (workers={max_workers})."
    )
    if not target:
        return existing

    client = MultimodalClient(
        provider=provider,
        model=model,
        api_key=api_key,
        temperature=0.7,
        enable_thinking=enable_thinking,
    )
    seed_pool_ascii = [
        AsciiSample(
            id=s.id,
            ascii_art=s.ascii_art,
            category=s.category,
            super_category=s.super_category,
            description=s.description,
            width=s.width,
            height=s.height,
            source=s.source,
        )
        for s in seeds
    ]
    write_lock = threading.Lock()

    def _evolve_one(cur: CuratedSample) -> List[CuratedSample]:
        seed_as = AsciiSample(
            id=cur.id,
            ascii_art=cur.ascii_art,
            category=cur.category,
            super_category=cur.super_category,
            description=cur.description,
            width=cur.width,
            height=cur.height,
            source=cur.source,
        )
        few_shots = [
            x for x in seed_pool_ascii if x.id != cur.id and x.super_category == cur.super_category
        ][:2]
        variants = evolve_seed(
            seed=seed_as,
            client=client,
            few_shots=few_shots,
            enable_refinement=enable_refinement,
        )
        out_list: List[CuratedSample] = []
        for v in variants:
            out_list.append(
                CuratedSample(
                    id=v.id,
                    ascii_art=v.ascii_art,
                    category=v.category,
                    super_category=cur.super_category,
                    description=v.description,
                    width=v.width,
                    height=v.height,
                    scale_bucket=get_scale_bucket(v.height),
                    quality_score=cur.quality_score,
                    rigidity=cur.rigidity,
                    orientation="none",
                    augmentation=v.source,
                    source="seed_and_evolve",
                )
            )
        return out_list

    with output_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(
        max_workers=max_workers
    ) as ex:
        futures = {ex.submit(_evolve_one, s): s for s in target}
        pbar = _tqdm(as_completed(futures), total=len(futures), desc="Seed-and-Evolve (parallel)")
        for fut in pbar:
            try:
                variants = fut.result()
            except Exception:
                continue
            with write_lock:
                for v in variants:
                    f.write(json.dumps(asdict(v), ensure_ascii=False) + "\n")
                    existing.append(v)
                f.flush()
            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(evolved=len(existing))

    return existing
