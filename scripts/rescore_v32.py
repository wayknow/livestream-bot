#!/usr/bin/env python3
"""Offline re-score frozen v3 Qwen3.5 reports with metric protocol v3.2."""

from __future__ import annotations

import json
import sys
import argparse
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_pipeline import (  # noqa: E402
    BENCHMARK_PATH,
    METRIC_VERSION,
    PROMPT_VERSION,
    TARGETS,
    LiveStreamEvaluator,
    _aggregate_target_passes,
    _evaluator_sha256,
    _git_commit,
    _git_dirty,
    _public_facts,
    _sha256_file,
    parse_prompt_facts,
)

REPORTS = [
    ("qwen3.5-4b-base-v32", "eval_results/eval_v3_qwen3.5-4b-base-v3-s0_20261126_160315.json"),
    ("qwen3.5-4b-sft-v32", "eval_results/eval_v3_qwen3.5-4b-sft-v3-s0_20261126_160739.json"),
    ("qwen3.5-4b-sft-v32-s1", "eval_results/eval_v3_qwen3.5-4b-sft-v3-s1_20261126_162147.json"),
    ("qwen3.5-9b-base-v32", "eval_results/eval_v3_qwen3.5-9b-base-v3-s0_20261126_163503.json"),
]


def rescore_report(evaluator: LiveStreamEvaluator, model_name: str, source_path: Path) -> dict:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    benchmark = {item["prompt"]: item for item in evaluator.benchmark}
    results = []
    for sample in source["sample_results"]:
        item = benchmark[sample["prompt"]]
        facts = parse_prompt_facts(sample["prompt"], item.get("facts"))
        metrics = evaluator.evaluate_single(sample["output"], sample["prompt"], facts=facts)
        results.append(
            {
                "benchmark_id": sample["benchmark_id"],
                "category": sample["category"],
                "scene": sample["scene"],
                "prompt": sample["prompt"],
                "facts": _public_facts(facts),
                "output": sample["output"],
                "metrics": metrics,
            }
        )

    aggregated = evaluator._aggregate_metrics(results)
    target_checks = {
        key: _aggregate_target_passes(key, aggregated[key])
        for key in TARGETS
        if key in aggregated and "mean" in aggregated[key]
    }
    report = {
        "model_name": model_name,
        "timestamp": datetime.now().isoformat(),
        "metric_version": METRIC_VERSION,
        "prompt_version": source.get("prompt_version", PROMPT_VERSION),
        "system_prompt": source.get("system_prompt"),
        "model_path": source.get("model_path"),
        "adapter_path": source.get("adapter_path"),
        "judge_model": source.get("judge_model"),
        "generation_params": source.get("generation_params"),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "evaluator_sha256": _evaluator_sha256(),
        "benchmark_size": len(results),
        "benchmark_sha256": _sha256_file(BENCHMARK_PATH),
        "targets": TARGETS,
        "target_checks": target_checks,
        "sample_results": results,
        "aggregated": aggregated,
        "source_report": str(source_path),
        "source_metric_version": source.get("metric_version"),
        "source_benchmark_sha256": source.get("benchmark_sha256"),
        "rescore_note": (
            "Offline re-score of frozen v3 generations with v3.2 metrics; "
            "no model generation was rerun."
        ),
    }
    for key in ("guard_meta", "guard_summary"):
        if key in source:
            report[key] = source[key]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", help="可选：要重算的 v3 报告路径")
    args = parser.parse_args()
    evaluator = LiveStreamEvaluator()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports = []
    sources = (
        [(Path(path).stem, Path(path)) for path in args.reports]
        if args.reports
        else [(name, ROOT / relative_path) for name, relative_path in REPORTS]
    )
    for model_name, source_path in sources:
        report = rescore_report(evaluator, model_name, source_path)
        evaluator.save_report(report, filename=f"eval_v32_rescore_{model_name}_{timestamp}.json")
        reports.append(report)

    print(f"\n{'=' * 60}")
    print("v3.2 离线重算对比（未重新生成）")
    print(f"{'=' * 60}")
    evaluator.print_comparison(reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
