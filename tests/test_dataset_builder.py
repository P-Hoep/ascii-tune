"""Unit tests for the dataset_builder subproject and HF publishing notebook."""

from __future__ import annotations

import json
import random
import unittest
from pathlib import Path

from dataset_builder.augment import (
    apply_deterministic_augmentations,
    flip_direction_in_text,
    frame_sample,
    has_embedded_text,
    mirror_ascii,
    mirror_sample,
    swap_palette_sample,
)
from dataset_builder.captioner import CuratedSample, get_scale_bucket
from dataset_builder.publish import generate_dataset_card, split_curated_dataset
from dataset_builder.sources import strip_artist_signatures


def _make_sample(
    sample_id: str = "s1",
    art: str = " /\\_/\\\n( o.o )\n > ^ <",
    category: str = "Cat",
    super_category: str = "Animals",
    description: str = "a cute cat facing left",
    quality_score: int = 4,
    orientation: str = "left",
) -> CuratedSample:
    lines = art.split("\n")
    w = max(len(ln) for ln in lines)
    h = len(lines)
    return CuratedSample(
        id=sample_id,
        ascii_art=art,
        category=category,
        super_category=super_category,
        description=description,
        width=w,
        height=h,
        scale_bucket=get_scale_bucket(h),
        quality_score=quality_score,
        rigidity="sensitive",
        orientation=orientation,
        augmentation="original",
        source="unit_test",
    )


class TestDatasetBuilder(unittest.TestCase):
    def test_strip_artist_signatures(self):
        art = "  /\\_/\\\n ( o.o )   jgs\n  > ^ <\n     ejm98\n  (PS)"
        cleaned = strip_artist_signatures(art)
        self.assertNotIn("jgs", cleaned)
        self.assertNotIn("ejm98", cleaned)
        self.assertNotIn("(PS)", cleaned)
        self.assertIn("/\\_/\\", cleaned)
        self.assertIn("( o.o )", cleaned)

    def test_mirror_ascii_and_sample(self):
        # Asymmetric arrow/bird pointing left
        art = "  /\\\n<(  )\n  \\\\"
        mirrored = mirror_ascii(art)
        # Expect directional glyphs swapped
        self.assertIn(">", mirrored)
        self.assertIn("//", mirrored)
        self.assertNotEqual(art, mirrored)

        sample = _make_sample(art=art, description="a small bird facing left", orientation="left")
        m_sample = mirror_sample(sample)
        self.assertIsNotNone(m_sample)
        self.assertEqual(m_sample.orientation, "right")
        self.assertIn("facing right", m_sample.description)
        self.assertEqual(m_sample.augmentation, "mirror")

    def test_flip_direction_in_text_no_double_replace(self):
        self.assertEqual(
            flip_direction_in_text("cat looking left with paw raised on the right"),
            "cat looking right with paw raised on the left",
        )

    def test_mirror_skips_embedded_text(self):
        art = "+-----------+\n| MERRY DAY |\n+-----------+"
        self.assertTrue(has_embedded_text(art))
        sample = _make_sample(art=art, description="a holiday greeting card", orientation="none")
        self.assertIsNone(mirror_sample(sample))

    def test_frame_and_palette_swap(self):
        art = "  * * *\n /\\_/\\\n( o.o )"
        sample = _make_sample(art=art, description="a starry cat")

        framed = frame_sample(sample, style_idx=0)
        self.assertEqual(framed.height, sample.height + 2)
        self.assertEqual(framed.width, sample.width + 4)
        self.assertIn("framed inside a simple border", framed.description)
        self.assertTrue(framed.ascii_art.startswith("+"))

        swapped = swap_palette_sample(sample, random.Random(0))
        self.assertIsNotNone(swapped)
        self.assertIn("+", swapped.ascii_art)
        self.assertNotIn("*", swapped.ascii_art)
        self.assertEqual(swapped.augmentation, "palette_swap")

    def test_apply_deterministic_augmentations(self):
        art = "  * /\\\n  <(  )\n    \\\\"
        samples = [_make_sample(sample_id=f"s{i}", art=art) for i in range(5)]
        aug = apply_deterministic_augmentations(
            samples,
            mirror_ratio=1.0,
            frame_ratio=1.0,
            palette_ratio=1.0,
            seed=42,
        )
        aug_types = {s.augmentation for s in aug}
        self.assertIn("mirror", aug_types)
        self.assertIn("palette_swap", aug_types)
        self.assertTrue(any(t.startswith("framed_") for t in aug_types))

    def test_split_curated_dataset_zero_unseen_leakage(self):
        originals = []
        for cat_idx in range(10):
            for item_idx in range(4):
                originals.append(
                    _make_sample(
                        sample_id=f"c{cat_idx}_{item_idx}",
                        category=f"Cat{cat_idx}",
                        super_category="Animals",
                    )
                )
        splits = split_curated_dataset(originals, unseen_category_ratio=0.2, eval_size=10, seed=42)
        train_cats = {s.category for s in splits["train_originals"]}
        unseen_cats = {s.category for s in splits["eval_und_unseen"]}
        self.assertTrue(len(unseen_cats) >= 1)
        self.assertTrue(train_cats.isdisjoint(unseen_cats))

        card = generate_dataset_card("user/test-ascii", splits["train_originals"], splits)
        self.assertIn("user/test-ascii", card)
        self.assertIn("license: cc-by-nc-4.0", card)
        self.assertIn("Animals", card)

    def test_scale_bucket(self):
        self.assertEqual(get_scale_bucket(1), "1D")
        self.assertEqual(get_scale_bucket(8), "<=10")
        self.assertEqual(get_scale_bucket(18), "<=20")
        self.assertEqual(get_scale_bucket(28), "<=30")
        self.assertEqual(get_scale_bucket(45), "<=50")
        self.assertEqual(get_scale_bucket(60), ">50")

    def test_notebook_json_valid(self):
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "Build_SVE_ASCII_Dataset_HF.ipynb"
        self.assertTrue(nb_path.exists())
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        self.assertGreaterEqual(len(data["cells"]), 8)

    def test_colab_10k_notebook_valid(self):
        nb_path = (
            Path(__file__).resolve().parent.parent
            / "notebooks"
            / "SVE_ASCII_Qwen3_5_2B_10K_A100_Colab.ipynb"
        )
        self.assertTrue(nb_path.exists())
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        self.assertEqual(data["metadata"]["colab"]["gpuType"], "A100")
        full_src = "\n".join("".join(c.get("source", [])) for c in data["cells"])
        self.assertIn("p-hoep/ascii-art-sve-10k", full_src)
        self.assertIn("Qwen/Qwen3.5-2B", full_src)
        self.assertIn("drive.mount", full_src)
        self.assertIn("AUTO_RESUME = True", full_src)


if __name__ == "__main__":
    unittest.main()
