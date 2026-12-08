#!/usr/bin/env python3
"""Audit cross-product sentence-template reuse in SFT JSONL files."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_pipeline import parse_prompt_facts  # noqa: E402


def load_rows(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8") as handle:
        if path.suffix == ".json":
            payload = json.load(handle)
            if "sample_results" not in payload:
                raise SystemExit(f"JSON audit input is not an eval report: {path}")
            return [
                {"prompt": row["prompt"], "output": row["output"]}
                for row in payload["sample_results"]
            ]
        return [json.loads(line) for line in handle if line.strip()]


def extract_prompt_output(row: Dict) -> Tuple[str, str]:
    if "messages" in row:
        messages = row["messages"]
        prompt = next(message["content"] for message in messages if message["role"] == "user")
        output = next(message["content"] for message in messages if message["role"] == "assistant")
        return prompt, output
    return row["prompt"], row["output"]


def split_sentences(text: str) -> List[str]:
    return [sentence.strip() for sentence in re.split(r"[。！？!?\n]+", text) if sentence.strip()]


def normalize_sentence(sentence: str, facts: Dict) -> str:
    replacements: List[Tuple[str, str]] = []
    if facts.get("product"):
        replacements.append((str(facts["product"]), "<PRODUCT>"))
    if facts.get("audience"):
        replacements.append((str(facts["audience"]), "<AUDIENCE>"))
    for point in sorted(facts.get("selling_points") or [], key=len, reverse=True):
        replacements.append((str(point), "<POINT>"))

    normalized = sentence
    for source, target in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        normalized = normalized.replace(source, target)
    normalized = re.sub(r"\d+(?:\.\d+)?", "<NUM>", normalized)
    normalized = re.sub(r"\s+", "", normalized)
    return normalized


def audit_rows(rows: Iterable[Dict]) -> Dict:
    sentence_counts: Counter = Counter()
    sentence_products: Dict[str, set] = {}
    opener_counts: Counter = Counter()
    sample_count = 0

    for row in rows:
        prompt, output = extract_prompt_output(row)
        facts = parse_prompt_facts(prompt)
        product = str(facts.get("product") or "<UNKNOWN>")
        sentences = split_sentences(output)
        if not sentences:
            continue
        sample_count += 1
        opener = normalize_sentence(sentences[0], facts)
        opener_counts[opener] += 1
        for sentence in sentences:
            template = normalize_sentence(sentence, facts)
            sentence_counts[template] += 1
            sentence_products.setdefault(template, set()).add(product)

    total_sentences = sum(sentence_counts.values())
    unique_sentences = len(sentence_counts)
    repeated_sentences = sum(
        count for count in sentence_counts.values() if count > 1
    )
    cross_product_templates = sum(
        1 for products in sentence_products.values() if len(products) > 1
    )
    top_sentence = sentence_counts.most_common(1)[0] if sentence_counts else ("", 0)
    top_opener = opener_counts.most_common(1)[0] if opener_counts else ("", 0)

    def ratio(numerator: int, denominator: int) -> float:
        return round(numerator / max(denominator, 1), 4)

    return {
        "sample_count": sample_count,
        "sentence_count": total_sentences,
        "unique_sentences": unique_sentences,
        "unique_sentence_ratio": ratio(unique_sentences, total_sentences),
        "repeated_sentences": repeated_sentences,
        "repeated_sentence_share": ratio(repeated_sentences, total_sentences),
        "cross_product_templates": cross_product_templates,
        "cross_product_template_ratio": ratio(cross_product_templates, unique_sentences),
        "opener_count": sum(opener_counts.values()),
        "unique_openers": len(opener_counts),
        "opener_unique_ratio": ratio(len(opener_counts), sum(opener_counts.values())),
        "top_template": top_sentence[0],
        "top_template_count": top_sentence[1],
        "top_template_share": ratio(top_sentence[1], total_sentences),
        "top_opener": top_opener[0],
        "top_opener_count": top_opener[1],
        "top_opener_share": ratio(top_opener[1], sum(opener_counts.values())),
        "most_common_templates": [
            {"template": template, "count": count, "share": ratio(count, total_sentences)}
            for template, count in sentence_counts.most_common(20)
        ],
    }


def gate_failures(report: Dict, args: argparse.Namespace) -> List[str]:
    failures: List[str] = []
    if report["unique_sentence_ratio"] < args.min_unique_ratio:
        failures.append(
            f"unique_sentence_ratio {report['unique_sentence_ratio']:.3f} < {args.min_unique_ratio:.3f}"
        )
    if report["repeated_sentence_share"] > args.max_repeated_share:
        failures.append(
            f"repeated_sentence_share {report['repeated_sentence_share']:.3f} > {args.max_repeated_share:.3f}"
        )
    if report["opener_unique_ratio"] < args.min_opener_unique_ratio:
        failures.append(
            f"opener_unique_ratio {report['opener_unique_ratio']:.3f} < {args.min_opener_unique_ratio:.3f}"
        )
    if report["top_template_share"] > args.max_top_template_share:
        failures.append(
            f"top_template_share {report['top_template_share']:.3f} > {args.max_top_template_share:.3f}"
        )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="JSONL files to audit")
    parser.add_argument("--min-unique-ratio", type=float, default=0.60)
    parser.add_argument("--max-repeated-share", type=float, default=0.25)
    parser.add_argument("--min-opener-unique-ratio", type=float, default=0.80)
    parser.add_argument("--max-top-template-share", type=float, default=0.02)
    parser.add_argument("--gate", action="store_true", help="Exit non-zero when thresholds fail")
    parser.add_argument("--json-out", help="Optional path for the full audit report")
    args = parser.parse_args()

    reports = []
    all_failures: Dict[str, List[str]] = {}
    for raw_path in args.paths:
        path = Path(raw_path)
        report = audit_rows(load_rows(path))
        failures = gate_failures(report, args)
        reports.append({"path": str(path), **report, "gate_failures": failures})
        all_failures[str(path)] = failures
        print(f"=== {path} ===")
        print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(reports, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.gate and any(all_failures.values()):
        for path, failures in all_failures.items():
            for failure in failures:
                print(f"GATE FAIL {path}: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
