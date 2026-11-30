#!/usr/bin/env python3
"""Build an anonymized, randomized human-review packet from eval reports."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


RUBRIC = """\
## 评分规则

每项 1–5 分，分数越高越好：

| 维度 | 1 分 | 3 分 | 5 分 |
|---|---|---|---|
| 自然度 | 明显机器拼接 | 基本通顺但套路化 | 像真人主播自然表达 |
| 事实准确 | 与输入矛盾或编造 | 有小问题 | 只使用输入事实 |
| 产品贴合 | 痛点和产品无关 | 略泛但能接受 | 痛点和人群贴合 |
| 说服力 | 没有购买理由 | 卖点讲清但平淡 | 有节奏、有记忆点 |
| 无重复/模板感 | 复读或高度模板 | 有固定句式 | 句式丰富、无明显复读 |

不要根据编号猜测模型；同一模型的两个版本已经混合打乱。事实只以每题给出的输入为准。
"""


def load_items(report_specs: list[str]) -> tuple[list[dict], dict]:
    items = []
    report_meta = {}
    benchmark_hashes = set()
    for spec in report_specs:
        if "=" not in spec:
            raise SystemExit(f"report must be label=path: {spec}")
        label, raw_path = spec.split("=", 1)
        path = Path(raw_path)
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
        hashes = {report.get("benchmark_sha256")}
        if len(hashes) != 1 or None in hashes:
            raise SystemExit(f"report has no single benchmark hash: {path}")
        benchmark_hashes.update(hashes)
        report_meta[label] = {
            "path": str(path),
            "model_name": report.get("model_name"),
            "prompt_version": report.get("prompt_version"),
        }
        for row in report["sample_results"]:
            items.append({
                "report_label": label,
                "report_path": str(path),
                "benchmark_id": row["benchmark_id"],
                "category": row["category"],
                "scene": row["scene"],
                "prompt": row["prompt"],
                "output": row["output"],
            })
    if len(benchmark_hashes) != 1:
        raise SystemExit("reports use different benchmarks; human review would not be paired")
    return items, report_meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="append", required=True, help="label=path, repeatable")
    parser.add_argument("--out-dir", default="human_review/unseen-v1-v4-vs-v5")
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    items, report_meta = load_items(args.report)
    rng = random.Random(args.seed)
    rng.shuffle(items)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = {}
    packet_lines = [
        "# 直播话术人工盲评包",
        "",
        "本包中的模型名称和原始样本编号已隐藏，题目顺序已随机打乱。",
        "",
        RUBRIC,
        "",
    ]
    for index, item in enumerate(items, start=1):
        review_id = f"RV{index:03d}"
        key[review_id] = {
            "report_label": item["report_label"],
            "report_path": item["report_path"],
            "benchmark_id": item["benchmark_id"],
        }
        packet_lines.extend([
            f"## {review_id}",
            "",
            f"**输入**：{item['prompt']}",
            "",
            "**话术**：",
            "",
            item["output"],
            "",
            "---",
            "",
        ])

    (out_dir / "review_packet.md").write_text("\n".join(packet_lines), encoding="utf-8")
    with open(out_dir / "scores.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "review_id",
            "naturalness_1_5",
            "factual_accuracy_1_5",
            "product_fit_1_5",
            "persuasiveness_1_5",
            "no_repetition_template_1_5",
            "notes",
        ])
        for review_id in key:
            writer.writerow([review_id, "", "", "", "", "", ""])

    mapping = {
        "seed": args.seed,
        "item_count": len(items),
        "reports": report_meta,
        "items": key,
    }
    (out_dir / "KEY_DO_NOT_SHARE.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out_dir / 'review_packet.md'}")
    print(f"wrote {out_dir / 'scores.csv'}")
    print(f"wrote {out_dir / 'KEY_DO_NOT_SHARE.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
