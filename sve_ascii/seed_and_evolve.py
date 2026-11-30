"""Seed-and-Evolve 3-stage ASCII art synthesis pipeline (Section 3.1 of SVE-ASCII).

Implements:
- Stage I:   Variable Style Analysis   s_i = E_mm(I_i, t_i) -> (C_p, S_l, rigidity)
- Stage II:  Guided Variant Generation a_i^(k) ~ p(a | s_i, a_i, F, m_k)
- Stage III: Visual Feedback Refinement a_i^(k) = G_review(I_i, I_hat_i^(k), s_i, m_k)

Supports Google Gemini (`google-genai`) and any OpenAI-compatible multimodal endpoint.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

from sve_ascii.dataset import (
    AsciiSample,
    clean_ascii_art,
    compute_art_dimensions,
    is_valid_ascii_art,
)
from sve_ascii.prompts import (
    EVOLUTION_MODE_INSTRUCTIONS,
    STAGE1_STYLE_ANALYSIS_PROMPT,
    STAGE2_VARIANT_GENERATION_PROMPT,
    STAGE3_VISUAL_REFINEMENT_PROMPT,
    parse_json_response,
)
from sve_ascii.render import image_to_png_bytes, render_ascii_to_base64_png, render_ascii_to_image


@dataclass
class StyleRules:
    character_palette: List[str]
    structural_logic: str
    rigidity: str  # "sensitive" | "insensitive"
    clean_description: str


class MultimodalClient:
    """Thin abstraction over DeepSeek Flash, Gemini, and OpenAI-compatible multimodal APIs."""

    def __init__(
        self,
        provider: str = "deepseek",
        model: str = "deepseek-flash",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        enable_thinking: bool = False,
    ) -> None:
        self.provider = provider.lower()
        self.model = model
        self.temperature = temperature
        self.enable_thinking = enable_thinking

        if self.provider == "deepseek":
            from openai import OpenAI

            key = api_key or os.environ.get("DEEPSEEK_API_KEY")
            if not key:
                raise ValueError("Set DEEPSEEK_API_KEY or pass api_key for DeepSeek provider.")
            self._client = OpenAI(
                api_key=key,
                base_url=base_url or "https://api.deepseek.com",
            )
        elif self.provider == "gemini":
            from google import genai

            key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise ValueError("Set GEMINI_API_KEY or pass api_key for Gemini provider.")
            self._client = genai.Client(api_key=key)
        elif self.provider == "openai":
            from openai import OpenAI

            key = api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ValueError("Set OPENAI_API_KEY or pass api_key for OpenAI provider.")
            self._client = OpenAI(api_key=key, base_url=base_url)
        else:
            raise ValueError(
                f"Unsupported provider: {provider}. Use 'deepseek', 'gemini', or 'openai'."
            )

    def generate_json(
        self,
        prompt: str,
        images: Optional[Sequence[Image.Image]] = None,
        max_retries: int = 3,
    ) -> Dict[str, Any]:
        """Send a text + optional images request and parse the JSON response."""
        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                raw_text = self._call_api(prompt, images or [])
                return parse_json_response(raw_text)
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"VLM JSON generation failed after {max_retries} attempts: {last_err}")

    def _call_api(self, prompt: str, images: Sequence[Image.Image]) -> str:
        if self.provider == "gemini":
            from google.genai import types

            contents: List[Any] = [prompt]
            for img in images:
                contents.append(
                    types.Part.from_bytes(
                        data=image_to_png_bytes(img),
                        mime_type="image/png",
                    )
                )
            cfg_kwargs: Dict[str, Any] = {
                "temperature": self.temperature,
                "response_mime_type": "application/json",
            }
            if "2.5-flash" in self.model and hasattr(types, "ThinkingConfig"):
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            response = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            return response.text or ""

        # DeepSeek Flash & OpenAI-compatible multimodal chat completion
        import base64

        if images:
            user_content: Any = [{"type": "text", "text": prompt}]
            for img in images:
                b64 = base64.b64encode(image_to_png_bytes(img)).decode("utf-8")
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )
        else:
            user_content = prompt

        req_kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": user_content}],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        if self.provider == "deepseek":
            req_kwargs["extra_body"] = {
                "thinking": {"type": "enabled" if self.enable_thinking else "disabled"}
            }

        resp = self._client.chat.completions.create(**req_kwargs)
        return resp.choices[0].message.content or ""


def select_evolution_modes(rigidity: str) -> List[str]:
    """Select adaptive evolution modes based on topological rigidity (Section 3.1, Stage II).

    - Visually sensitive entities (e.g., organic animals): micro-perturbation + global
    - Visually insensitive objects (e.g., rigid vehicles/items): creative + global (+ micro)
    """
    if rigidity.strip().lower() == "sensitive":
        return ["micro", "global"]
    return ["creative", "global", "micro"]


def format_few_shot_block(few_shots: Sequence[AsciiSample]) -> str:
    """Format retrieved few-shot demonstrations F for Stage II style locking."""
    if not few_shots:
        return ""
    lines = ["Few-Shot Reference Examples (for stylistic consistency):"]
    for idx, ex in enumerate(few_shots, start=1):
        lines.append(f"Example {idx} ({ex.description}):\n<art>\n{ex.ascii_art}\n</art>")
    return "\n".join(lines) + "\n"


def evolve_seed(
    seed: AsciiSample,
    client: MultimodalClient,
    few_shots: Optional[Sequence[AsciiSample]] = None,
    modes_override: Optional[Sequence[str]] = None,
    enable_refinement: bool = True,
) -> List[AsciiSample]:
    """Run all 3 stages of Seed-and-Evolve on a single seed AsciiSample."""
    seed_img = render_ascii_to_image(seed.ascii_art)

    # --- Stage I: Variable Style Analysis ---
    stage1_prompt = STAGE1_STYLE_ANALYSIS_PROMPT.format(
        category=seed.category,
        ascii_art=seed.ascii_art,
    )
    s1_out = client.generate_json(stage1_prompt, images=[seed_img])
    rules = StyleRules(
        character_palette=list(s1_out.get("character_palette", [])),
        structural_logic=str(s1_out.get("structural_logic", "Line-art")),
        rigidity=str(s1_out.get("rigidity", "sensitive")),
        clean_description=str(s1_out.get("clean_description", seed.description)),
    )

    modes = list(modes_override) if modes_override else select_evolution_modes(rules.rigidity)
    few_shot_block = format_few_shot_block(few_shots or [])
    evolved: List[AsciiSample] = []

    for mode_idx, mode in enumerate(modes):
        mode_instr = EVOLUTION_MODE_INSTRUCTIONS[mode]

        # --- Stage II: Guided Variant Generation ---
        stage2_prompt = STAGE2_VARIANT_GENERATION_PROMPT.format(
            character_palette=", ".join(rules.character_palette) or "standard ASCII line-art",
            structural_logic=rules.structural_logic,
            mode_name=mode,
            mode_instruction=mode_instr,
            few_shot_block=few_shot_block,
            seed_description=rules.clean_description,
            seed_art=seed.ascii_art,
        )
        s2_out = client.generate_json(stage2_prompt, images=[seed_img])
        draft_art = clean_ascii_art(str(s2_out.get("ascii_art", "")))
        if not draft_art:
            continue

        instruction = str(s2_out.get("instruction", "")).strip() or rules.clean_description
        category = str(s2_out.get("category", seed.category)).strip() or seed.category
        final_art = draft_art

        # --- Stage III: Visual Feedback Refinement ---
        if enable_refinement:
            draft_img = render_ascii_to_image(draft_art)
            stage3_prompt = STAGE3_VISUAL_REFINEMENT_PROMPT.format(
                instruction=instruction,
                mode_name=mode,
                character_palette=", ".join(rules.character_palette) or "standard ASCII line-art",
                structural_logic=rules.structural_logic,
                draft_art=draft_art,
            )
            s3_out = client.generate_json(stage3_prompt, images=[seed_img, draft_img])
            refined = clean_ascii_art(str(s3_out.get("refined_ascii_art", "")))
            if refined:
                final_art = refined

        if not is_valid_ascii_art(final_art):
            continue

        w, h = compute_art_dimensions(final_art)
        evolved.append(
            AsciiSample(
                id=f"{seed.id}_evolve_{mode}_{mode_idx}",
                ascii_art=final_art,
                category=category,
                super_category=seed.super_category,
                description=instruction,
                width=w,
                height=h,
                source=f"seed_and_evolve:{mode}",
            )
        )

    return evolved


def run_seed_and_evolve_batch(
    seeds: Sequence[AsciiSample],
    output_path: str | Path,
    client: MultimodalClient,
    max_seeds: Optional[int] = None,
    enable_refinement: bool = True,
) -> List[AsciiSample]:
    """Run Seed-and-Evolve over a batch of seeds with incremental JSONL checkpointing."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: skip already processed seed IDs
    processed_seed_ids = set()
    existing: List[AsciiSample] = []
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            existing.append(AsciiSample(**row))
            if "_evolve_" in row.get("id", ""):
                processed_seed_ids.add(row["id"].split("_evolve_")[0])

    target_seeds = list(seeds[:max_seeds] if max_seeds else seeds)
    all_results = list(existing)

    from tqdm.auto import tqdm

    with out.open("a", encoding="utf-8") as f:
        pbar = tqdm(target_seeds, desc="Seed-and-Evolve")
        for idx, seed in enumerate(pbar):
            if seed.id in processed_seed_ids:
                continue
            # Pick up to 2 few-shot examples from the same super_category
            few_shots = [
                s for s in seeds if s.id != seed.id and s.super_category == seed.super_category
            ][:2]
            try:
                variants = evolve_seed(
                    seed=seed,
                    client=client,
                    few_shots=few_shots,
                    enable_refinement=enable_refinement,
                )
            except Exception as exc:
                print(f"[warn] Seed {seed.id} ({idx+1}/{len(target_seeds)}) failed: {exc}")
                continue

            for v in variants:
                f.write(json.dumps(asdict(v), ensure_ascii=False) + "\n")
                all_results.append(v)
            f.flush()
            pbar.set_postfix(evolved=len(all_results))

    return all_results
