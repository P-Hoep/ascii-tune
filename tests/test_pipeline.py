"""Unit tests for SVE-ASCII prompts, rendering, dataset pipeline, evaluators, and Colab notebook."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from sve_ascii.dataset import (
    AsciiSample,
    build_benchmark_records,
    build_sft_records,
    clean_ascii_art,
    compute_art_dimensions,
    compute_dataset_stats,
    deduplicate_samples,
    is_valid_ascii_art,
    split_train_and_benchmark,
)
from sve_ascii.evaluator import (
    evaluate_generation_offline,
    evaluate_understanding_direct_offline,
    evaluate_understanding_select_offline,
)
from sve_ascii.prompts import (
    compute_composite_score,
    extract_art,
    format_generation_messages,
    format_understanding_direct_messages,
    format_understanding_select_messages,
    parse_json_response,
    strip_thinking,
)
from sve_ascii.render import render_ascii_to_base64_png, render_ascii_to_image

SAMPLE_CAT = " /\\_/\\\n( o.o )\n > ^ <"
SAMPLE_BOAT = "   /|\\\n  /_|_\\\n\\_______/\n~~~~~~~~~"


class TestPromptsAndScoring(unittest.TestCase):
    def test_extract_art_strict_and_fallback(self):
        art, strict = extract_art(f"<think>plan</think>\n<art>\n{SAMPLE_CAT}\n</art>")
        self.assertTrue(strict)
        self.assertEqual(art, SAMPLE_CAT)

        art2, strict2 = extract_art(f"```ascii\n{SAMPLE_CAT}\n```")
        self.assertFalse(strict2)
        self.assertEqual(art2, SAMPLE_CAT)

    def test_composite_score_exact_weights(self):
        # 0.25*1 + 0.35*0.5 + 0.15*0.8 + 0.15*0.6 + 0.10*1.0 = 0.735
        score = compute_composite_score(
            {"SA": 1.0, "IF": 0.5, "SC": 0.8, "SL": 0.6, "CE": 1.0}
        )
        self.assertAlmostEqual(score, 0.735, places=6)

    def test_parse_json_with_thinking_and_fence(self):
        raw = '<think>checking...</think>\n```json\n{"is_correct": true, "confidence": 0.95}\n```'
        parsed = parse_json_response(raw)
        self.assertTrue(parsed["is_correct"])
        self.assertAlmostEqual(parsed["confidence"], 0.95)

    def test_strip_thinking(self):
        self.assertEqual(strip_thinking("<think>abc</think>\nCat"), "Cat")

    def test_message_builders(self):
        gen = format_generation_messages("Draw a cat.", SAMPLE_CAT)
        self.assertEqual(len(gen), 3)
        self.assertIn("<art>", gen[2]["content"])

        und = format_understanding_direct_messages(SAMPLE_CAT, "a cat")
        self.assertEqual(len(und), 3)
        self.assertIn(SAMPLE_CAT, und[1]["content"])

        sel = format_understanding_select_messages(SAMPLE_CAT, ["Cat", "Dog", "Boat", "Tree"], "Cat")
        self.assertEqual(len(sel), 3)
        self.assertIn("- Cat", sel[1]["content"])


class TestRenderer(unittest.TestCase):
    def test_render_ascii_to_image_and_base64(self):
        img = render_ascii_to_image(SAMPLE_CAT)
        self.assertGreaterEqual(img.width, 128)
        self.assertGreaterEqual(img.height, 128)
        b64 = render_ascii_to_base64_png(SAMPLE_CAT)
        self.assertTrue(len(b64) > 100)


class TestDatasetPipeline(unittest.TestCase):
    def _make_dummy_samples(self):
        samples = []
        cats = ["Cat", "Dog", "Boat", "Tree", "Car", "Owl", "Fish", "House", "Cup", "Star"]
        for i, cat in enumerate(cats):
            for j in range(4):
                art = f"  /\\_/\\  \n ( {i}.{j} ) \n  > ^ <  "
                cleaned = clean_ascii_art(art)
                w, h = compute_art_dimensions(cleaned)
                samples.append(
                    AsciiSample(
                        id=f"s_{i}_{j}",
                        ascii_art=cleaned,
                        category=cat,
                        super_category="Test",
                        description=f"a cute {cat.lower()} variant {j}",
                        width=w,
                        height=h,
                        source="unit_test",
                    )
                )
        return samples

    def test_clean_and_validate(self):
        raw = "\n\n    /\\_/\\   \n   ( o.o )  \n    > ^ <   \n\n"
        cleaned = clean_ascii_art(raw)
        self.assertEqual(cleaned.splitlines()[0], " /\\_/\\")
        self.assertTrue(is_valid_ascii_art(cleaned))
        self.assertFalse(is_valid_ascii_art("hello world this is just plain english text\nanother line of text"))

    def test_dedup_split_and_format(self):
        samples = self._make_dummy_samples()
        deduped = deduplicate_samples(samples + [samples[0]])
        self.assertEqual(len(deduped), len(samples))

        splits = split_train_and_benchmark(
            deduped,
            unseen_category_ratio=0.2,
            seen_eval_size=5,
            unseen_eval_size=5,
            gen_recall_size=5,
            gen_generalization_size=5,
            seed=42,
        )
        train_cats = {s.category for s in splits["train"]}
        unseen_cats = {s.category for s in splits["eval_und_unseen"]}
        self.assertTrue(train_cats.isdisjoint(unseen_cats))

        joint = build_sft_records(splits["train"], task_mode="joint")
        gen_only = build_sft_records(splits["train"], task_mode="generation_only")
        und_only = build_sft_records(splits["train"], task_mode="understanding_only")
        self.assertEqual(len(gen_only), len(splits["train"]))
        self.assertEqual(len(und_only), 2 * len(splits["train"]))
        self.assertEqual(len(joint), 3 * len(splits["train"]))

        all_cats = sorted({s.category for s in deduped})
        bench = build_benchmark_records(splits, all_categories=all_cats)
        self.assertIn("gen_recall", bench)
        self.assertIn("gen_generalization", bench)
        self.assertIn("und_seen_direct", bench)
        self.assertIn("und_unseen_select", bench)

        stats = compute_dataset_stats(deduped)
        self.assertEqual(stats["count"], len(deduped))


class TestOfflineEvaluators(unittest.TestCase):
    def test_generation_offline_catches_loops(self):
        good = {"raw_output": f"<art>\n{SAMPLE_BOAT}\n</art>"}
        loop = {"raw_output": "<art>\n" + "\n".join(["| | | |"] * 12) + "\n</art>"}
        res = evaluate_generation_offline([good, loop])
        self.assertEqual(res["summary"]["format_compliance"], 1.0)
        self.assertEqual(res["summary"]["no_loop_rate"], 0.5)

    def test_understanding_offline(self):
        sel_preds = [
            {"id": "1", "ground_truth": "Cat", "options": ["Cat", "Dog", "Car", "Tree"], "raw_output": "Cat"},
            {"id": "2", "ground_truth": "Boat", "options": ["Cat", "Dog", "Boat", "Tree"], "raw_output": "Dog"},
        ]
        sel_res = evaluate_understanding_select_offline(sel_preds)
        self.assertEqual(sel_res["summary"]["accuracy_pct"], 50.0)

        dir_preds = [
            {"id": "1", "category": "Cat", "ground_truth": "a cute cat", "raw_output": "An ASCII drawing of a cat."},
            {"id": "2", "category": "Boat", "ground_truth": "a sailboat", "raw_output": "A tree in a forest."},
        ]
        dir_res = evaluate_understanding_direct_offline(dir_preds)
        self.assertEqual(dir_res["summary"]["proxy_accuracy_pct"], 50.0)


class TestColabNotebookValid(unittest.TestCase):
    def test_notebook_json_and_structure(self):
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "SVE_ASCII_Qwen3_0_6B_Colab.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 10)
        for cell in nb["cells"]:
            self.assertIn(cell["cell_type"], {"markdown", "code"})
            self.assertIsInstance(cell["source"], list)


if __name__ == "__main__":
    unittest.main()
