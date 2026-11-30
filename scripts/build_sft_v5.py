#!/usr/bin/env python3
"""Build SFT-v5 with broader phrasing and safer pain-point transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_sft_v4 import DURATIONS, PRODUCTS, build_prompt, evaluate_reference  # noqa: E402
from eval_pipeline import SYSTEM_PROMPT, TARGETS, LiveStreamEvaluator, parse_prompt_facts  # noqa: E402


def build_reference_v5(product: Dict, selling_points: List[str], facts: Dict, rng: random.Random) -> str:
    audience = facts.get("audience") or "姐妹们"
    pain = rng.choice(product["pains"])
    benefit = rng.choice(product["benefits"])
    lead_point = selling_points[0]
    rest_points = selling_points[1:]

    opener = rng.choice([
        f"今天聊聊{product['name']}吧。",
        f"今天带大家看{product['name']}。",
        f"今天不绕弯，直接说{product['name']}。",
        f"先说说今天这款{product['name']}。",
        f"今天问{product['name']}的人不少。",
        f"今天一次说清，{product['name']}怎么挑。",
    ])
    pain_line = rng.choice([
        f"有没有{audience}最怕{pain}？",
        f"{audience}是不是也遇到过{pain}？",
        f"买{product['name']}，是不是最怕选错？",
        f"有没有{audience}挑{product['name']}挑花眼？",
        f"{audience}是不是总被{pain}困扰？",
        f"说个常见的，{audience}是不是也怕{pain}？",
    ])
    pain_extra = rng.choice([
        "选来选去，总觉得差点意思啊。",
        "这事儿确实挺闹心啊。",
        "很多人都有这个烦恼啊。",
        "遇到这种情况，确实很影响心情啊。",
    ])
    solution = rng.choice([
        f"这款{product['name']}主打{lead_point}。",
        f"先看{lead_point}，这款{product['name']}做得很扎实。",
        f"这款{product['name']}的重点是{lead_point}。",
        f"它把{lead_point}做到了位。",
        f"我比较看重它的{lead_point}。",
    ])
    solution_extra = rng.choice([
        f"再加上{'、'.join(rest_points)}，日常用着省心。" if rest_points else "日常用着也很省心。",
        f"还有{'、'.join(rest_points)}，这一点很实用。" if rest_points else "这一点很实用。",
        f"另外{'、'.join(rest_points)}，用起来更顺手。" if rest_points else "用起来更顺手。",
    ])
    benefit_line = rng.choice([
        f"用下来，{benefit}，真的省心啊。",
        f"实际体验就是，{benefit}吧。",
        f"这点很直接，{benefit}呢。",
        f"日常用着，{benefit}，确实舒服啊。",
    ])
    interaction_mid = rng.choice([
        "家人们，先别划走。",
        "听我说，姐妹们看过来。",
        "想要的先扣1。",
        "家人们，看到这里先别走。",
    ])
    interaction_check = rng.choice([
        "对不对？",
        "是不是很心动？",
        "有没有同感？",
        "这几点你满意吗？",
    ])

    price = facts.get("price")
    original_price = facts.get("original_price")
    promotion = (facts.get("promotion") or [None])[0]
    if price is not None and original_price:
        price_line = rng.choice([
            f"平时{original_price:g}元，直播间{price:g}元啦。",
            f"原价{original_price:g}元，今天直播间{price:g}元啦。",
            f"直播间到手{price:g}元，比平时划算吧。",
        ])
    elif price is not None:
        price_line = rng.choice([
            f"直播间{price:g}元啦。",
            f"今天到手价{price:g}元吧。",
            f"直播间只要{price:g}元呢。",
        ])
    elif promotion:
        price_line = rng.choice([
            f"直播间{promotion}，很划算。",
            f"今天直播间有限时优惠，{promotion}。",
            f"直播间活动是{promotion}。",
        ])
    else:
        price_line = rng.choice([
            "价格以直播间为准。",
            "价格以直播间为准，喜欢的别错过。",
        ])

    stock = facts.get("stock")
    urgent_promo = bool(promotion and any(word in promotion for word in ["限时", "倒计时", "最后", "半价"]))
    if stock:
        urgency = rng.choice([
            f"最后{stock}{facts.get('stock_unit') or '单'}，卖完就没了。",
            f"库存只剩{stock}{facts.get('stock_unit') or '单'}。",
            f"最后只剩{stock}{facts.get('stock_unit') or '单'}了。",
        ])
    elif urgent_promo:
        urgency = rng.choice([
            "优惠就这一波，别错过。",
            "活动时间有限，看中就别拖。",
        ])
    else:
        urgency = rng.choice([
            "喜欢的可以先收藏。",
            "有需要再看一眼。",
        ])

    interaction_cta = rng.choice([
        "想要的扣1，我给你们留。",
        "想要的在公屏打想要。",
        "听懂的扣1。",
        "看中的打想要。",
    ])
    final_cta = rng.choice([
        "点击下方链接，赶紧下单！",
        "购物车已经上好，马上去拍！",
        "喜欢的赶紧拍下吧！",
        "别犹豫，直接冲！",
    ])
    return "".join([
        opener,
        pain_line,
        pain_extra,
        solution,
        solution_extra,
        benefit_line,
        interaction_mid,
        interaction_check,
        price_line,
        urgency,
        interaction_cta,
        final_cta,
    ])


def build_split(products: List[Dict], count: int, rng: random.Random, evaluator: LiveStreamEvaluator) -> Tuple[List[Dict], Dict]:
    per_product = max(1, count // len(products))
    samples: List[Dict] = []
    seen_prompts = set()
    seen_outputs = set()
    failures: Counter = Counter()
    attempts = 0
    max_attempts = count * 60

    while len(samples) < count and attempts < max_attempts:
        for product in products:
            if len(samples) >= count:
                break
            made = 0
            local_attempts = 0
            while made < per_product and local_attempts < 120:
                attempts += 1
                local_attempts += 1
                k = rng.choice([2, 3, min(4, len(product["selling_points"]))])
                k = max(2, min(k, len(product["selling_points"])))
                selling_points = rng.sample(product["selling_points"], k)
                duration = rng.choice(DURATIONS)
                audience = product.get("audience") if rng.random() < 0.70 else None
                variant = rng.choices(
                    ["none", "price", "stock", "promo", "price_stock", "price_promo"],
                    weights=[34, 22, 14, 10, 10, 10],
                    k=1,
                )[0]
                if variant in {"stock", "price_stock"} and not product.get("stock"):
                    variant = "price" if variant == "price_stock" else "none"
                if variant in {"promo", "price_promo"} and not product.get("promotion"):
                    variant = "price" if variant == "price_promo" else "none"
                prompt, facts = build_prompt(product, selling_points, duration, audience, variant)
                if prompt in seen_prompts:
                    continue
                output = build_reference_v5(product, selling_points, facts, rng)
                if output in seen_outputs:
                    continue
                passed, failed = evaluate_reference(
                    evaluator,
                    prompt,
                    output,
                    parse_prompt_facts(prompt, facts),
                )
                if not passed:
                    failures.update(failed)
                    continue
                seen_prompts.add(prompt)
                seen_outputs.add(output)
                samples.append({
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": output},
                    ],
                    "meta": {"product": product["name"], "category": product["category"], "variant": variant},
                })
                made += 1
        if len(samples) >= count:
            break

    stats = {
        "requested": count,
        "written": len(samples),
        "prompt_unique": len(seen_prompts),
        "prompt_unique_ratio": round(len(seen_prompts) / max(len(samples), 1), 3),
        "output_unique": len(seen_outputs),
        "output_unique_ratio": round(len(seen_outputs) / max(len(samples), 1), 3),
        "attempts": attempts,
        "reference_metric_passes": len(samples),
        "reference_metric_pass_ratio": round(len(samples) / max(len(samples) + sum(failures.values()), 1), 3),
        "failure_counts": dict(failures),
    }
    return samples, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/sft_v5")
    parser.add_argument("--train-size", type=int, default=600)
    parser.add_argument("--valid-size", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    with open(ROOT / "data" / "sft_v4" / "metadata.json", encoding="utf-8") as handle:
        v4_metadata = json.load(handle)
    products_by_name = {product["name"]: product for product in PRODUCTS}
    train_products = [products_by_name[name] for name in v4_metadata["train_products"]]
    valid_products = [products_by_name[name] for name in v4_metadata["valid_products"]]

    rng = random.Random(args.seed)
    evaluator = LiveStreamEvaluator()
    train_samples, train_stats = build_split(train_products, args.train_size, rng, evaluator)
    valid_samples, valid_stats = build_split(valid_products, args.valid_size, rng, evaluator)
    if len(train_samples) < args.train_size * 0.9 or len(valid_samples) < args.valid_size * 0.9:
        raise SystemExit(f"dataset generation fell short: train={len(train_samples)} valid={len(valid_samples)}")

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in [("train.jsonl", train_samples), ("valid.jsonl", valid_samples)]:
        with open(out_dir / filename, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    unseen_products = set()
    with open(ROOT / "data" / "benchmark_unseen_prompts.jsonl", encoding="utf-8") as handle:
        for line in handle:
            unseen_products.add(json.loads(line)["facts"]["product"])
    training_products = {product["name"] for product in PRODUCTS}
    metadata = {
        "version": "sft-v5",
        "seed": args.seed,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "system_prompt": SYSTEM_PROMPT,
        "train_products": [product["name"] for product in train_products],
        "valid_products": [product["name"] for product in valid_products],
        "unseen_benchmark_overlap": sorted(training_products & unseen_products),
        "train": train_stats,
        "valid": valid_stats,
        "split": "same product split as SFT-v4; unseen benchmark remains fully held out",
        "validation_gate": "every reference passes all v3.2 targets",
    }
    if metadata["unseen_benchmark_overlap"]:
        raise SystemExit("SFT-v5 training data overlaps the unseen benchmark")
    (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
