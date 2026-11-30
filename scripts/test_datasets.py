#!/usr/bin/env python3
"""Regression tests for frozen benchmarks and generated SFT data."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_pipeline import TARGETS, LiveStreamEvaluator, _target_passes, parse_prompt_facts  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class DatasetTests(unittest.TestCase):
    def test_unseen_benchmark_is_frozen_and_disjoint(self):
        benchmark_path = ROOT / "data" / "benchmark_unseen_prompts.jsonl"
        metadata = json.loads((ROOT / "data" / "benchmark_unseen_metadata.json").read_text(encoding="utf-8"))
        payload = benchmark_path.read_text(encoding="utf-8")
        rows = load_jsonl(benchmark_path)
        self.assertTrue(metadata["frozen"])
        self.assertEqual(hashlib.sha256(payload.encode("utf-8")).hexdigest(), metadata["sha256"])
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({row["id"] for row in rows}), 40)
        self.assertEqual(len({row["facts"]["product"] for row in rows}), 40)
        self.assertEqual(Counter(row["category"] for row in rows), Counter(metadata["category_counts"]))
        self.assertFalse(metadata["sft_product_overlap"])
        self.assertFalse(metadata["legacy_benchmark_overlap"])
        for row in rows:
            parsed = parse_prompt_facts(row["prompt"])
            self.assertEqual(parsed["product"], row["facts"]["product"])
            self.assertEqual(parsed["selling_points"], row["facts"]["selling_points"])
            self.assertEqual(parsed["stock"], row["facts"]["stock"])
            self.assertEqual(parsed["promotion"], row["facts"]["promotion"])

    def test_sft_v5_is_product_disjoint_from_unseen_benchmark(self):
        metadata = json.loads((ROOT / "data" / "sft_v5" / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["train"]["written"], 600)
        self.assertEqual(metadata["valid"]["written"], 120)
        self.assertEqual(metadata["train"]["prompt_unique_ratio"], 1.0)
        self.assertEqual(metadata["valid"]["prompt_unique_ratio"], 1.0)
        self.assertFalse(metadata["unseen_benchmark_overlap"])
        self.assertFalse(set(metadata["train_products"]) & set(metadata["valid_products"]))

    def test_all_sft_v5_references_pass_targets(self):
        evaluator = LiveStreamEvaluator()
        for filename in ("train.jsonl", "valid.jsonl"):
            for row in load_jsonl(ROOT / "data" / "sft_v5" / filename):
                prompt = row["messages"][1]["content"]
                output = row["messages"][2]["content"]
                metrics = evaluator.evaluate_single(output, prompt)
                failed = [key for key in TARGETS if not _target_passes(key, metrics[key])]
                self.assertFalse(failed, f"{filename} reference failed: {failed}")


if __name__ == "__main__":
    unittest.main()
