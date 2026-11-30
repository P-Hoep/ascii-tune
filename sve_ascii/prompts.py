"""Prompt templates, output parsers, and composite scoring from the SVE-ASCII paper.

Faithfully implements:
- Appendix B.1: ASCII Art Generation (Text-to-Art)
- Appendix B.2: ASCII Art Understanding (Direct Understanding & Category Selection)
- Appendix C.1: Multi-Dimensional VLM-as-Judge for Generation (SA, IF, SC, SL, CE)
- Appendix C.2: Semantic Equivalence LLM-as-Judge for Understanding
- Section 3.1: Seed-and-Evolve 3-stage synthesis prompts
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Appendix B.1: ASCII Art Generation (Text-to-Art)
# ---------------------------------------------------------------------------

GEN_SYSTEM_PROMPT = (
    "You are an ASCII art generation expert.\n"
    "Your goal is to create precise and structurally correct ASCII art based on user requests.\n"
    "Output format:\n"
    "<art>\n"
    "[Final ASCII Art]\n"
    "</art>"
)

# ---------------------------------------------------------------------------
# Appendix B.2: ASCII Art Understanding (Art-to-Text)
# ---------------------------------------------------------------------------

UND_SYSTEM_PROMPT = (
    "You are an expert in interpreting ASCII art. "
    "Describe the content of the following ASCII illustration precisely."
)

UND_DIRECT_USER_TEMPLATE = (
    "What is depicted in the following ASCII art?\n"
    "<art>\n"
    "{ascii_art}\n"
    "</art>"
)

UND_SELECT_USER_TEMPLATE = (
    "What is depicted in the following ASCII art?\n"
    "<art>\n"
    "{ascii_art}\n"
    "</art>\n"
    "Please select the correct category from the options below.\n"
    "Options:\n"
    "{options_list}\n"
    'Please respond with only the category name (e.g., "Cat", "Wolf").'
)

# ---------------------------------------------------------------------------
# Appendix C.1: VLM-as-Judge for Generation
# ---------------------------------------------------------------------------

JUDGE_GEN_PROMPT_TEMPLATE = """You are a strict expert ASCII Art Critic. Your job is to verify if the generated art MATCHES the user's request: "{instruction}".
Inputs Provided:
- 1. The rendered IMAGE (Visual check).
- 2. The raw TEXT characters (Structure check).

Raw ASCII art text:
<art>
{ascii_art}
</art>

Evaluate on these 5 dimensions (Score 0.0 to 1.0):
- SA (Semantic Alignment): Visually looks like the main object requested?
- IF (Instruction Faithfulness): Follows constraints (e.g., "facing left")?
- SC (Structural Coherence): Lines connected? Shape closed and logical?
- SL (Spatial Logic): Parts (head, legs) in correct relative positions?
- CE (Character Efficiency): Clean? Penalize spamming/grid-filling.

CRITICAL INSTRUCTIONS:
1. TRANSCRIPTION FIRST: MUST "read" the art from the image first.
   - If text: type exact letters; If object: describe orientation objectively.
2. COMPARE: Transcription vs. Request (e.g., User "left" vs. You see "right" -> low IF).

Output JSON format ONLY:
{{
  "SA": <float>, "IF": <float>, "SC": <float>,
  "SL": <float>, "CE": <float>,
  "reasoning": "<short explanation>"
}}"""

# Exact composite score weights from Section 4.1 (Pages 5-6)
COMPOSITE_WEIGHTS: Dict[str, float] = {
    "SA": 0.25,
    "IF": 0.35,
    "SC": 0.15,
    "SL": 0.15,
    "CE": 0.10,
}

# ---------------------------------------------------------------------------
# Appendix C.2: LLM-as-Judge for Understanding
# ---------------------------------------------------------------------------

JUDGE_UND_PROMPT_TEMPLATE = """You are an intelligent evaluator. Task: Determine if the Model's Output conveys the same meaning as the Ground Truth.
Inputs:
- Ground Truth: {ground_truth}
- Model's Output: {model_output}
Evaluation Criteria:
1. Semantic Equivalence: Focus on meaning/intent, not exact wording.
2. Allow Synonyms: Be flexible with paraphrasing (e.g., "taxi" matches "cab").
3. Ignore Noise: Disregard punctuation, casing, typos, or polite fillers.
Output JSON format ONLY:
{{ "is_correct": <bool>, "confidence": <float>, "reasoning": "<Very brief explanation>" }}"""

# ---------------------------------------------------------------------------
# Section 3.1: Seed-and-Evolve Synthesis Prompts
# ---------------------------------------------------------------------------

STAGE1_STYLE_ANALYSIS_PROMPT = """You are an expert in ASCII art analysis.
Given the rendered image and raw text of the following seed ASCII art, extract its explicit style rules:
1. Character Palette (C_p): the exact set of boundary and texture glyphs used.
2. Structural Logic (S_l): the geometric topology and drawing style (e.g., "Sparse and Angular Line-art", "Compact Kawaii Emoticon", "Dense Shaded Outline").
3. Topological Rigidity: classify whether the subject is "sensitive" (organic/animal morphology where style is tightly coupled to outline) or "insensitive" (rigid/geometric objects/vehicles where style decouples from geometry).
4. Clean Description: a concise, accurate natural-language description of what the ASCII art depicts (without artist names or watermarks).

Seed Category: {category}
Seed Raw Text:
<art>
{ascii_art}
</art>

Output JSON format ONLY:
{{
  "character_palette": ["<char>", ...],
  "structural_logic": "<concise topology description>",
  "rigidity": "sensitive" | "insensitive",
  "clean_description": "<natural language description>"
}}"""

STAGE2_VARIANT_GENERATION_PROMPT = """You are an ASCII art synthesis expert.
Your task is to create a NEW ASCII art variant by evolving the provided seed while strictly preserving its visual style rules.

Style Rules:
- Character Palette (C_p): {character_palette}
- Structural Logic (S_l): {structural_logic}

Evolution Mode: {mode_name}
Mode Instruction: {mode_instruction}

{few_shot_block}
Seed Description: {seed_description}
Seed ASCII Art:
<art>
{seed_art}
</art>

Generate a new variant following the evolution mode and style rules.
Output JSON format ONLY:
{{
  "instruction": "<clear natural-language prompt/description for the new variant>",
  "category": "<short semantic category label>",
  "ascii_art": "<the new ASCII art using \\n for newlines>"
}}"""

STAGE3_VISUAL_REFINEMENT_PROMPT = """You are an ASCII art quality control and refinement expert.
You are given:
1. The rendered image of the SEED ASCII art (reference style).
2. The rendered image of the DRAFT variant ASCII art.
3. The raw text of the draft variant and the required style rules.

Target Instruction: {instruction}
Evolution Mode: {mode_name}
Style Rules:
- Character Palette (C_p): {character_palette}
- Structural Logic (S_l): {structural_logic}

Draft ASCII Art:
<art>
{draft_art}
</art>

Inspect the rendered draft image against the target instruction and seed style.
Fix any structural misalignments, broken contours, shifted lines, or stylistic drift while strictly adhering to the style rules.
If the draft is already clean and faithful, return it unchanged.

Output JSON format ONLY:
{{
  "issues_found": "<brief list of visual issues or 'none'>",
  "refined_ascii_art": "<the final corrected ASCII art using \\n for newlines>"
}}"""

EVOLUTION_MODE_INSTRUCTIONS: Dict[str, str] = {
    "micro": (
        "Micro-perturbation: Keep the same subject and overall silhouette, but modify a local "
        "attribute, pose, direction, or add a small detail (e.g., facing the opposite direction, "
        "wearing a hat/glasses, adding a star or heart nearby)."
    ),
    "creative": (
        "Creative variant: Perform a category-level transformation into a related but distinct "
        "object or concept while strictly keeping the same character palette and line-art style "
        "(e.g., car -> pickup truck or bus, book -> cup, spider -> scorpion)."
    ),
    "global": (
        "Global structural variant: Apply a coherent global geometric transformation such as "
        "making the subject taller, wider, smaller, or mirrored while preserving clean alignment "
        "and the exact same stylistic rules."
    ),
}


# ---------------------------------------------------------------------------
# Message Builders
# ---------------------------------------------------------------------------


def format_generation_messages(
    instruction: str,
    ascii_art: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build chat messages for Text-to-ASCII generation (Appendix B.1)."""
    messages = [
        {"role": "system", "content": GEN_SYSTEM_PROMPT},
        {"role": "user", "content": instruction.strip()},
    ]
    if ascii_art is not None:
        messages.append(
            {"role": "assistant", "content": f"<art>\n{ascii_art}\n</art>"}
        )
    return messages


def format_understanding_direct_messages(
    ascii_art: str,
    description: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build chat messages for Direct Understanding (Appendix B.2)."""
    messages = [
        {"role": "system", "content": UND_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": UND_DIRECT_USER_TEMPLATE.format(ascii_art=ascii_art),
        },
    ]
    if description is not None:
        messages.append({"role": "assistant", "content": description.strip()})
    return messages


def format_understanding_select_messages(
    ascii_art: str,
    options: List[str],
    answer: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build chat messages for Category Selection (Appendix B.2)."""
    options_list = "\n".join(f"- {opt}" for opt in options)
    messages = [
        {"role": "system", "content": UND_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": UND_SELECT_USER_TEMPLATE.format(
                ascii_art=ascii_art,
                options_list=options_list,
            ),
        },
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer.strip()})
    return messages


# ---------------------------------------------------------------------------
# Output Parsers & Scoring
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_ART_TAG_RE = re.compile(r"<art>[ \t]*\r?\n(.*?)\r?\n?[ \t]*</art>", re.DOTALL)
_ART_TAG_INLINE_RE = re.compile(r"<art>(.*?)</art>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:ascii|text|txt)?[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove Qwen3 <think>...</think> blocks if present."""
    return _THINK_RE.sub("", text).strip()


def extract_art(raw_output: str) -> tuple[str, bool]:
    """Extract ASCII art from model output.

    Returns:
        (extracted_art, used_strict_art_tags)
    """
    cleaned = strip_thinking(raw_output)
    match = _ART_TAG_RE.search(cleaned) or _ART_TAG_INLINE_RE.search(cleaned)
    if match:
        return match.group(1).strip("\r\n"), True

    fence = _CODE_FENCE_RE.search(cleaned)
    if fence:
        return fence.group(1).strip("\r\n"), False

    return cleaned.strip("\r\n"), False


def parse_json_response(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from an LLM/VLM judge response."""
    cleaned = strip_thinking(text)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = _JSON_BLOCK_RE.search(cleaned)
        if match:
            return json.loads(match.group(0))
        raise


def compute_composite_score(scores: Dict[str, float]) -> float:
    """Compute the paper's weighted Composite Score (Section 4.1).

    Comp = 0.25*SA + 0.35*IF + 0.15*SC + 0.15*SL + 0.10*CE
    """
    total = 0.0
    for key, weight in COMPOSITE_WEIGHTS.items():
        val = float(scores.get(key, 0.0))
        val = max(0.0, min(1.0, val))
        total += weight * val
    return round(total, 6)
