"""Multi-source 2D human-drawn ASCII art ingestion, signature stripping, and deduplication.

Sources (strictly 2D multi-line human line-art — zero bitmap converters):
1. ASCIIEval/ASCIIEval     (signature-stripped, style='structure' only; highest dedup priority)
2. ASCIIEval/ASCIITune     (train.jsonl)
3. KerryLuo/ASCIIBench     (final_dataset.jsonl, MIT)
4. apehex/ascii-art        (asciiart config)
5. Thufail/Ascii-Art-Animals (richly human-captioned animal pieces)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Sequence

from sve_ascii.dataset import (
    AsciiSample,
    _tqdm,
    clean_ascii_art,
    compute_art_dimensions,
    deduplicate_samples,
    is_valid_ascii_art,
    load_apehex_asciiart,
    load_asciibench_dataset,
    load_asciieval_dataset,
    load_asciitune_dataset,
)

# Common classic ASCII artist initials that appear standalone at edges/bottoms
_ARTIST_SIGNATURE_LINE_RE = re.compile(
    r"^\s*(?:jgs|ejm\d*|mrf|vk|hjw|dwb|snd|ctr|lgb|pb|sk|pjl|b'ger|ldb|ldb/\w+|"
    r"\(ps\)|-?ccw-?|gilo\d*'?|by\s+[a-z][a-z0-9._\-\s]{1,28})\s*$",
    re.IGNORECASE,
)
_TRAILING_SIG_RE = re.compile(
    r"(\s{2,})(?:jgs|ejm\d*|mrf|hjw|dwb|snd|ctr|lgb|\(PS\))\s*$",
    re.IGNORECASE,
)


def strip_artist_signatures(ascii_art: str) -> str:
    """Remove standalone artist-initial lines and trailing edge initials cleanly."""
    lines = ascii_art.split("\n")
    cleaned_lines: List[str] = []
    for idx, line in enumerate(lines):
        # Drop standalone signature lines at top or bottom 2 lines
        is_edge = idx < 2 or idx >= len(lines) - 2
        if is_edge and _ARTIST_SIGNATURE_LINE_RE.match(line):
            continue
        # Strip trailing isolated artist initials (preceded by >=2 spaces)
        line = _TRAILING_SIG_RE.sub("", line).rstrip()
        cleaned_lines.append(line)
    return clean_ascii_art("\n".join(cleaned_lines))


def load_thufail_animals(
    min_lines: int = 3,
    max_lines: int = 32,
    min_width: int = 6,
    max_width: int = 76,
    max_chars: int = 1400,
    min_non_space_chars: int = 15,
) -> List[AsciiSample]:
    """Load `Thufail/Ascii-Art-Animals` (125 richly human-captioned 2D pieces)."""
    from datasets import load_dataset

    ds = load_dataset("Thufail/Ascii-Art-Animals", split="train")
    samples: List[AsciiSample] = []

    for idx, row in enumerate(_tqdm(ds, desc="Filtering Thufail/Ascii-Art-Animals")):
        art = strip_artist_signatures(clean_ascii_art(row.get("ascii") or ""))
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
        cat = str(row.get("creature") or "Animal").strip().title()
        desc = str(row.get("content") or f"a {cat.lower()}").strip().rstrip(".")
        w, h = compute_art_dimensions(art)
        samples.append(
            AsciiSample(
                id=f"thufail_{idx}",
                ascii_art=art,
                category=cat,
                super_category="Animals",
                description=desc,
                width=w,
                height=h,
                source="Thufail/Ascii-Art-Animals",
            )
        )
    return samples


def ingest_all_2d_sources(
    sources: Sequence[str] = ("asciieval", "thufail", "asciitune", "asciibench", "apehex"),
    cache_dir: Path = Path("data/dataset_builder/raw"),
    min_lines: int = 3,
    max_lines: int = 32,
    min_width: int = 6,
    max_width: int = 76,
    min_non_space_chars: int = 15,
    max_chars: int = 1400,
    strip_signatures: bool = True,
) -> List[AsciiSample]:
    """Load, clean, strip artist signatures, and deduplicate all selected 2D sources."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    filter_kw = dict(
        min_lines=min_lines,
        max_lines=max_lines,
        min_width=min_width,
        max_width=max_width,
        min_non_space_chars=min_non_space_chars,
        max_chars=max_chars,
    )

    raw: List[AsciiSample] = []
    if "asciieval" in sources:
        ae = load_asciieval_dataset(**filter_kw, structure_only=True)
        print(f"  [ASCIIEval]  {len(ae):5d} samples (signature-cleaned, line-art)")
        raw.extend(ae)
    if "thufail" in sources:
        th = load_thufail_animals(**filter_kw)
        print(f"  [Thufail]    {len(th):5d} samples (rich human captions)")
        raw.extend(th)
    if "asciitune" in sources:
        at = load_asciitune_dataset(**filter_kw)
        print(f"  [ASCIITune]  {len(at):5d} samples")
        raw.extend(at)
    if "asciibench" in sources:
        ab = load_asciibench_dataset(
            cache_path=cache_dir / "asciibench_final_dataset.jsonl",
            **filter_kw,
        )
        print(f"  [ASCIIBench] {len(ab):5d} samples")
        raw.extend(ab)
    if "apehex" in sources:
        ap = load_apehex_asciiart(**filter_kw)
        print(f"  [apehex]     {len(ap):5d} samples")
        raw.extend(ap)

    if strip_signatures:
        cleaned: List[AsciiSample] = []
        for s in raw:
            if s.source == "ASCIIEval":
                cleaned.append(s)
                continue
            new_art = strip_artist_signatures(s.ascii_art)
            if not is_valid_ascii_art(new_art, **filter_kw):
                continue
            w, h = compute_art_dimensions(new_art)
            cleaned.append(
                AsciiSample(
                    id=s.id,
                    ascii_art=new_art,
                    category=s.category,
                    super_category=s.super_category,
                    description=s.description,
                    width=w,
                    height=h,
                    source=s.source,
                )
            )
        raw = cleaned

    deduped = deduplicate_samples(raw)
    print(f"Total unique cleaned 2D ASCII art pieces: {len(deduped)}")
    return deduped
