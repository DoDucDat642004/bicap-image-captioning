"""Offline format, contiguous ID coverage, and optional image-folder alignment checks."""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent
WORD_RE = re.compile(r"[\wÀ-ỹ]", re.UNICODE)


class VietnameseCaptionDatasetIntegrityTests(unittest.TestCase):
    def test_captions_corpus_has_14628_clean_rows_across_2931_contiguous_ids(self) -> None:
        raw = (DATASET_DIR / "captions.txt").read_text(encoding="utf-8")
        self.assertNotIn("\t", raw, "captions.txt must not contain raw tab characters")
        lines = raw.splitlines()
        self.assertEqual(len(lines), 14628)

        seen: set[tuple[str, str]] = set()
        referenced_images: set[str] = set()
        for idx, line in enumerate(lines, start=1):
            self.assertIn(",", line, f"Missing comma delimiter at line {idx}")
            image_name, caption = line.split(",", 1)
            image_name = image_name.strip()
            caption = caption.strip()
            self.assertRegex(image_name, r"^\d{7}\.jpg$", f"Invalid image ID at line {idx}: {image_name}")
            words = [tok for tok in caption.split() if WORD_RE.search(tok)]
            self.assertGreaterEqual(len(words), 2, f"Stub or empty caption at line {idx}: {line!r}")
            pair = (image_name, caption)
            self.assertNotIn(pair, seen, f"Duplicate (image, caption) at line {idx}: {pair}")
            seen.add(pair)
            referenced_images.add(image_name)

        expected_ids = {f"{i:07d}.jpg" for i in range(1, 2932)}
        self.assertEqual(referenced_images, expected_ids)

        images_env = os.environ.get("BICAP_VI_IMAGES_DIR")
        if images_env:
            images_dir = Path(images_env)
            disk_images = {p.name for p in images_dir.iterdir() if p.is_file()}
            self.assertEqual(referenced_images - disk_images, set(), "Captions reference missing images")
            self.assertEqual(disk_images - referenced_images, set(), "Orphan images without captions exist")


if __name__ == "__main__":
    unittest.main()
