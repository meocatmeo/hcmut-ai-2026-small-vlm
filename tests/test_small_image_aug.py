"""Tests for readable small-image augmentation."""

import random
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from src.datagen.small_image_aug import assign_small_sizes, choose_size, text_height_px
from src.train.train_sft import VisionResponseOnlyCollator


def page(size: tuple[int, int], font_px: int) -> Image.Image:
    img = Image.new("RGB", size, "white")
    d, f = ImageDraw.Draw(img), ImageFont.load_default(size=font_px)
    for y in range(10, size[1] - font_px, font_px * 2):
        d.text((10, y), "Tong cong 125.000 ngay 12/08/2024", fill="black", font=f)
    return img


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [7]


class FakeProcessor:
    tokenizer = FakeTokenizer()

    def __init__(self) -> None:
        self.sizes: list[list[tuple[int, int]]] = []

    def apply_chat_template(self, *a: object, **k: object) -> str:
        return "x"

    def __call__(self, text: list[str], images: list[Image.Image], **k: object) -> dict:
        self.sizes.append([i.size for i in images])
        ids = torch.tensor([[1, 7, 5, 6]] * len(text))
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class TestSmallImageAug(unittest.TestCase):
    def test_text_height_tracks_font_size(self) -> None:
        small, large = text_height_px(page((900, 600), 14)), text_height_px(page((900, 600), 28))
        self.assertIsNotNone(small)
        self.assertAlmostEqual(large / small, 2.0, delta=0.35)
        self.assertIsNone(text_height_px(Image.new("RGB", (300, 300), "white")))

    def test_choose_size_keeps_text_readable_and_aspect(self) -> None:
        for seed in range(50):
            w, h = choose_size((1000, 800), 14.0, random.Random(seed), 100_000, 350_000, 7.0)
            self.assertGreaterEqual(14.0 * w / 1000, 6.95)
            self.assertLessEqual(w * h, 351_000)
            self.assertAlmostEqual(w / h, 1.25, delta=0.01)
        self.assertIsNone(choose_size((1000, 800), 8.0, random.Random(0), 100_000, 350_000, 7.0))
        self.assertIsNone(choose_size((1000, 800), None, random.Random(0), 100_000, 350_000, 7.0))
        self.assertIsNone(choose_size((330, 300), 14.0, random.Random(0), 100_000, 350_000, 7.0))

    def test_share_and_collator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp) / "a.png")
            page((1000, 800), 28).save(p)
            msgs = [{"role": "user", "content": [{"type": "image"}]}]
            rows = [{"images": [p], "clean_images": [p], "messages": msgs, "task": "part1_schema_guided"}] * 20
            out, stats = assign_small_sizes(rows, 0.35, 100_000, 350_000, 7.0, 1)
            again, _ = assign_small_sizes(rows, 0.35, 100_000, 350_000, 7.0, 1)
            self.assertEqual(out, again)
            self.assertEqual(stats["shrunk"], 7)
            row = next(r for r in out if "resize_to" in r)
            plain = next(r for r in out if "resize_to" not in r)
            proc = FakeProcessor()
            VisionResponseOnlyCollator(proc, use_critical_weights=False, enable_clean_pairs=True)([row, plain])
            self.assertEqual(proc.sizes[0], [tuple(row["resize_to"]), (1000, 800)])
            self.assertEqual(proc.sizes[1], [(1000, 800)] * 2)  # the distillation teacher keeps full resolution


if __name__ == "__main__":
    unittest.main()
