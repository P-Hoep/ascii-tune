"""Fixed 2D character-grid codec (exact 96-token printable ASCII + <MASK>).

Token IDs:
- 0       : <MASK> (used during MaskGIT / discrete masked diffusion)
- 1 .. 95 : printable ASCII chr(32) (' ') .. chr(126) ('~')
  Specifically, token 1 == ' ' (SPACE_TOKEN_ID).
"""

from __future__ import annotations

from typing import List, Tuple

MASK_TOKEN_ID = 0
ASCII_START = 32  # ' '
ASCII_END = 126   # '~'
NUM_PRINTABLE = ASCII_END - ASCII_START + 1  # 95
VOCAB_SIZE = NUM_PRINTABLE + 1               # 96 (0=<MASK>, 1..95=printable)
SPACE_TOKEN_ID = 1                           # chr(32) -> 1


def char_to_id(ch: str) -> int:
    code = ord(ch)
    if ASCII_START <= code <= ASCII_END:
        return (code - ASCII_START) + 1
    return SPACE_TOKEN_ID


def id_to_char(tok_id: int) -> str:
    if 1 <= tok_id <= NUM_PRINTABLE:
        return chr(ASCII_START + tok_id - 1)
    return " "


def encode_ascii_to_grid(
    ascii_art: str,
    height: int = 32,
    width: int = 64,
    center: bool = True,
) -> List[List[int]]:
    """Convert raw 2D ASCII art into an exact [height, width] integer grid.

    Centers the drawing vertically and horizontally on a space-padded canvas so
    2D positional embeddings learn consistent spatial structure.
    """
    raw_lines = [ln.rstrip() for ln in ascii_art.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    # Trim empty top/bottom rows
    while raw_lines and not raw_lines[0].strip():
        raw_lines.pop(0)
    while raw_lines and not raw_lines[-1].strip():
        raw_lines.pop()

    if not raw_lines:
        return [[SPACE_TOKEN_ID] * width for _ in range(height)]

    # Remove common left indentation before centering
    non_empty = [ln for ln in raw_lines if ln.strip()]
    min_indent = min(len(ln) - len(ln.lstrip(" ")) for ln in non_empty)
    lines = [ln[min_indent:] if len(ln) >= min_indent else "" for ln in raw_lines]

    # Truncate if larger than canvas
    lines = lines[:height]
    lines = [ln[:width] for ln in lines]

    art_h = len(lines)
    art_w = max((len(ln) for ln in lines), default=0)

    row_off = (height - art_h) // 2 if center else 0
    col_off = (width - art_w) // 2 if center else 0

    grid = [[SPACE_TOKEN_ID] * width for _ in range(height)]
    for r_idx, ln in enumerate(lines):
        r = row_off + r_idx
        if 0 <= r < height:
            for c_idx, ch in enumerate(ln):
                c = col_off + c_idx
                if 0 <= c < width:
                    grid[r][c] = char_to_id(ch)
    return grid


def decode_grid(grid: List[List[int]], crop: bool = True) -> str:
    """Convert a [height, width] token ID grid back into clean 2D ASCII art."""
    lines = ["".join(id_to_char(int(tok)) for tok in row).rstrip() for row in grid]
    if not crop:
        return "\n".join(lines)

    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ""

    non_empty = [ln for ln in lines if ln.strip()]
    min_indent = min(len(ln) - len(ln.lstrip(" ")) for ln in non_empty)
    if min_indent > 0:
        lines = [ln[min_indent:] if len(ln) >= min_indent else "" for ln in lines]
    return "\n".join(lines)
