#!/usr/bin/env python3
"""Build SFT-v6 with eight rhetorical structures and low template reuse."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_templates import audit_rows  # noqa: E402
from build_sft_v4 import DURATIONS, PRODUCTS, build_prompt, evaluate_reference  # noqa: E402
from eval_pipeline import SYSTEM_PROMPT, TARGETS, LiveStreamEvaluator, parse_prompt_facts  # noqa: E402


STRUCTURES = [
    "问答切入",
    "场景故事",
    "成分材质讲解",
    "对比测评",
    "异议处理",
    "短口播清单",
    "选购指南",
    "共情种草",
]

TEMPLATE_GATE = {
    "min_unique_sentence_ratio": 0.20,
    "max_repeated_sentence_share": 0.85,
    "min_opener_unique_ratio": 0.80,
    "max_top_template_share": 0.03,
}


def template_gate_failures(audit: Dict) -> List[str]:
    failures: List[str] = []
    if audit["unique_sentence_ratio"] < TEMPLATE_GATE["min_unique_sentence_ratio"]:
        failures.append("unique_sentence_ratio")
    if audit["repeated_sentence_share"] > TEMPLATE_GATE["max_repeated_sentence_share"]:
        failures.append("repeated_sentence_share")
    if audit["opener_unique_ratio"] < TEMPLATE_GATE["min_opener_unique_ratio"]:
        failures.append("opener_unique_ratio")
    if audit["top_template_share"] > TEMPLATE_GATE["max_top_template_share"]:
        failures.append("top_template_share")
    return failures


def join_points(points: Sequence[str], rng: random.Random) -> str:
    if len(points) <= 1:
        return points[0] if points else ""
    if len(points) > 2:
        return "、".join(points)
    separator = rng.choice(["、", "和", "还有"])
    return separator.join(points)


def audience_of(facts: Dict, rng: random.Random) -> str:
    return facts.get("audience") or rng.choice(["姐妹", "姐妹们"])


def pain_lines(product: Dict, facts: Dict, rng: random.Random) -> List[str]:
    audience = audience_of(facts, rng)
    pain = rng.choice(product["pains"])
    name = product["name"]
    return rng.choice([
        [f"有没有{audience}，最怕{pain}啊？", f"{pain}这件事，碰上一次就很烦吧。"],
        [f"{audience}遇到{pain}，是不是特别烦？", f"买{name}之前，这个问题真得先想清楚。"],
        [f"说个常见的，{pain}是不是很影响体验？", f"很多人挑{name}，就是被这件事折腾过。"],
        [f"有没有{audience}，被{pain}困扰很久了？", f"选{name}之前，先把需求捋明白吧。"],
        [f"平时最怕什么？就是{pain}啊。", f"这个问题不解决，换多少款都别扭。"],
        [f"{pain}，是不是很多人都踩过坑？", f"挑{name}的时候，这一点最容易被忽略。"],
        [f"先问一句，{audience}会被{pain}困扰吗？", f"这种场景，确实挺让人头疼的。"],
    ])


def calm_lines(product: Dict, rng: random.Random) -> List[str]:
    name = product["name"]
    return rng.choice([
        [f"今天这个{name}，我按实际使用场景说吧。"],
        [f"今天把{name}拆开讲，省得大家踩坑啊。"],
        [f"这个{name}，我想从最影响体验的地方讲起呢。"],
        [f"今天聊{name}，先给一个明确结论吧。"],
        [f"这款{name}，重点不是堆参数，而是解决问题啊。"],
        [f"今天说清楚，{name}到底适合什么人吧。"],
        [f"先看这个{name}，它的思路挺明确呢。"],
        [f"今天不绕弯，{name}的优点和边界都讲啦。"],
    ])


def point_lines(points: Sequence[str], benefit: str, rng: random.Random) -> List[str]:
    lead = points[0]
    rest = list(points[1:])
    rest_text = join_points(rest, rng) if rest else ""
    all_text = join_points(points, rng)
    return rng.choice([
        [f"先看{lead}，这是最核心的一步。", f"再加上{rest_text}，{benefit}。" if rest_text else f"日常用着，{benefit}。"],
        [f"第一，{lead}。"] + ([f"第二，{rest[0]}。"] if rest else []) + ([f"第三，{rest[1]}。"] if len(rest) > 1 else []) + [f"合在一起，{benefit}。"],
        [f"它把{all_text}放在一起。", f"实际用下来，{benefit}。"],
        [f"我更看重{lead}，这一步最影响体验。", f"另外{rest_text}也补齐了，{benefit}。" if rest_text else f"用起来，{benefit}。"],
        [f"{lead}先打底。", f"{rest_text}跟上，整体{benefit}。" if rest_text else f"日常用着，{benefit}。"],
        [f"核心卖点就这些：{all_text}。", f"不是只堆参数，{benefit}才是关键。"],
        [f"先说{lead}，这点很容易被忽略。", f"再看{rest_text}，日常场景都能接住。" if rest_text else f"日常场景里，{benefit}。"],
        [f"{lead}负责基础体验。", f"{rest_text}负责把细节补齐，{benefit}。" if rest_text else f"用起来，{benefit}。"],
    ])


def benefit_line(benefit: str, rng: random.Random) -> str:
    return rng.choice([
        f"用下来，{benefit}啊。",
        f"日常用着，{benefit}，挺省心吧。",
        f"说到底，就是{benefit}呢。",
        f"这个结果，才是真正有用的吧。",
        f"实际场景里，{benefit}啦。",
        f"用久了你会发现，{benefit}啊。",
    ])


def append_benefit(lines: List[str], benefit: str, rng: random.Random) -> None:
    if any(benefit in line for line in lines):
        return
    lines.append(benefit_line(benefit, rng))


def interaction_mid(rng: random.Random) -> str:
    return rng.choice([
        "这一点是不是很关键？",
        "听到这里，有没有同感呢？",
        "你们是不是会先看这一点啊？",
        "这个细节是不是很容易忽略？",
        "姐妹们会在意这个吗？",
        "这个思路，是不是很实用啊？",
        "是不是说到你平时最烦的地方了？",
    ])


def audience_line(facts: Dict, rng: random.Random) -> str:
    audience = audience_of(facts, rng)
    return rng.choice([
        f"{audience}，这个点是不是很重要啊？",
        f"姐妹们，这种场景是不是很常见呢？",
        f"家人们，你们更在意哪一点啊？",
        f"有没有同感的姐妹呢？",
        f"这几点，你觉得哪个最实用啊？",
        f"听到这里，是不是有点心动呢？",
        f"{audience}，我说到你心里了吗？",
        f"对不对，姐妹们？",
    ])


def price_lines(facts: Dict, rng: random.Random) -> List[str]:
    price = facts.get("price")
    original = facts.get("original_price")
    promotion = (facts.get("promotion") or [None])[0]
    if price is not None and original is not None:
        return rng.choice([
            [f"原价{original:g}元，直播价{price:g}元。"],
            [f"到手{price:g}元，平时要{original:g}元。"],
            [f"直播间{price:g}元，原价{original:g}元。"],
            [f"现在{price:g}元，原价{original:g}元。"],
        ])
    if price is not None:
        return rng.choice([
            [f"直播间{price:g}元。"],
            [f"到手价{price:g}元。"],
            [f"这波价格{price:g}元。"],
            [f"直播价只要{price:g}元。"],
        ])
    if promotion:
        return rng.choice([
            [f"直播间还有{promotion}。"],
            [f"这次活动是{promotion}。"],
            [f"今天能给到{promotion}。"],
        ])
    return rng.choice([
        [],
        ["价格以直播间为准，先看好规格。"],
        ["具体价格看直播间，别急着拍错。"],
    ])


def urgency_lines(facts: Dict, rng: random.Random) -> List[str]:
    stock = facts.get("stock")
    unit = facts.get("stock_unit") or "单"
    promotion = (facts.get("promotion") or [None])[0]
    urgent_promo = bool(promotion and any(word in promotion for word in ["限时", "倒计时", "最后", "半价"]))
    if stock is not None:
        return rng.choice([
            [f"最后{stock}{unit}，卖完就没了。"],
            [f"库存只剩{stock}{unit}，拍完就结束。"],
            [f"最后{stock}{unit}，手慢就拍不到。"],
            [f"只剩{stock}{unit}，卖完这波就停。"],
        ])
    if urgent_promo:
        return rng.choice([
            ["限时优惠已经进入倒计时。"],
            ["这波限时活动正在倒计时，别拖啦。"],
            ["限时优惠到点就结束，看中就趁现在啊。"],
        ])
    return []


def excited_line(rng: random.Random) -> str:
    return rng.choice([
        "这点是真的省心啊。",
        "实际体验会更直接呢。",
        "这个差别真的明显吧。",
        "用起来确实舒服啊。",
        "这一步真的很关键呢。",
        "我会直接看这个细节。",
        "这个设计真的实用啊。",
        "说实话，这点真的加分。",
    ])


def cta_line(rng: random.Random) -> str:
    return rng.choice([
        "想要的赶紧扣1，我把链接挂上啦。",
        "想要这个规格的，赶紧扣1吧。",
        "需要的马上扣1，我给你们留啊。",
        "看中的赶紧扣1，我把细节发出来。",
        "想了解的马上扣1，链接在下面啊。",
        "想要的赶紧打想要，我按顺序留。",
        "有需要的赶紧扣1，别拍错规格啦。",
        "想要的马上扣1，我让助理挂链接啊。",
    ])


def build_qa(product: Dict, points: List[str], facts: Dict, rng: random.Random) -> str:
    benefit = rng.choice(product["benefits"])
    lines = pain_lines(product, facts, rng) + calm_lines(product, rng)
    lines += point_lines(points, benefit, rng)
    lines.append(interaction_mid(rng))
    if rng.random() < 0.55:
        append_benefit(lines, benefit, rng)
    lines.append(audience_line(facts, rng))
    lines += price_lines(facts, rng)
    lines.append(excited_line(rng))
    lines += urgency_lines(facts, rng)
    lines.append(cta_line(rng))
    return "".join(lines)


def build_story(product: Dict, points: List[str], facts: Dict, rng: random.Random) -> str:
    benefit = rng.choice(product["benefits"])
    pain = rng.choice(product["pains"])
    audience = audience_of(facts, rng)
    scenes = [
        f"有没有{audience}，最近正被{pain}困扰？",
        f"本来想省点事，结果{pain}反而更烦，是不是啊？",
        f"一开始没把{pain}当回事，后来越用越别扭吧。",
        f"平时不觉得，真遇到{pain}才知道多影响体验呢。",
        f"{audience}，是不是最怕{pain}一直反复？",
    ]
    lines = [rng.choice(scenes)]
    lines += calm_lines(product, rng)
    lines += point_lines(points, benefit, rng)
    lines.append(interaction_mid(rng))
    if rng.random() < 0.5 and not any(benefit in line for line in lines):
        lines.append(f"这种时候，{benefit}，才是真的解决问题吧。")
    else:
        append_benefit(lines, benefit, rng)
    lines.append(f"{audience}，这种场景是不是很熟悉啊？" if rng.random() < 0.5 else audience_line(facts, rng))
    lines += price_lines(facts, rng)
    lines.append(excited_line(rng))
    lines += urgency_lines(facts, rng)
    lines.append(cta_line(rng))
    return "".join(lines)


def build_ingredient(product: Dict, points: List[str], facts: Dict, rng: random.Random) -> str:
    benefit = rng.choice(product["benefits"])
    name = product["name"]
    audience = audience_of(facts, rng)
    pain = rng.choice(product["pains"])
    leads = [
        f"买{name}，最怕{pain}一直没解决，是不是啊？",
        f"{audience}被{pain}困扰，挑{name}是不是很没底？",
        f"说个实在的，{pain}是不是真的很难忽略？",
        f"先问一句，{audience}是不是也被{pain}烦过？",
        f"选{name}之前，是不是先看{pain}怎么处理？",
    ]
    lines = [rng.choice(leads)] + calm_lines(product, rng) + point_lines(points, benefit, rng)
    lines.append(interaction_mid(rng))
    lines.append(rng.choice([
        "方法用对，比一味加量更重要吧。",
        "先把基础做稳，效果才不容易反复呢。",
        "别急着追求立竿见影，日常坚持更关键啊。",
        "细节讲清楚，大家买的时候才不慌。",
    ]))
    lines.append(audience_line(facts, rng))
    append_benefit(lines, benefit, rng)
    lines += price_lines(facts, rng)
    lines.append(excited_line(rng))
    lines += urgency_lines(facts, rng)
    lines.append(cta_line(rng))
    return "".join(lines)


def build_compare(product: Dict, points: List[str], facts: Dict, rng: random.Random) -> str:
    benefit = rng.choice(product["benefits"])
    pain = rng.choice(product["pains"])
    name = product["name"]
    lines = [rng.choice([
        f"以前挑{name}，最怕{pain}，是不是踩坑踩怕了？",
        f"普通款用久了，{pain}还是没解决，是不是很无奈啊？",
        f"同样花钱，有的{name}一用就别扭，是不是很亏？",
        f"老办法和新思路差在哪，是不是该对比一下啊？",
        f"买{name}总遇到{pain}，是不是还没找到对的路子？",
    ])]
    lines += calm_lines(product, rng)
    lines += point_lines(points, benefit, rng)
    lines.append(interaction_mid(rng))
    lines.append(rng.choice([
        f"和那种只解决表面的款比，它更像从根上处理问题吧。",
        f"差别不在花哨，而在每天用起来顺不顺手啊。",
        f"它不是参数更漂亮，而是场景接得更完整呢。",
        f"对比完就明白，真正省心的是这些细节啦。",
    ]))
    lines.append(audience_line(facts, rng))
    lines += price_lines(facts, rng)
    lines.append(excited_line(rng))
    lines += urgency_lines(facts, rng)
    lines.append(cta_line(rng))
    return "".join(lines)


def build_objection(product: Dict, points: List[str], facts: Dict, rng: random.Random) -> str:
    benefit = rng.choice(product["benefits"])
    name = product["name"]
    objection = rng.choice(product["pains"])
    lines = [rng.choice([
        f"有人担心{objection}，是不是啊？",
        f"买{name}之前，最怕的就是{objection}，对不对？",
        f"评论区常问{objection}怎么办，是不是啊？",
        f"大家最在意的，是不是{objection}这个问题？",
        f"{objection}这个顾虑，是不是一直没解决？",
    ])]
    lines += calm_lines(product, rng)
    lines += point_lines(points, benefit, rng)
    lines.append(interaction_mid(rng))
    lines.append(rng.choice([
        f"针对{objection}，它的处理方式很清楚吧。",
        f"所以这个顾虑，不用靠猜，直接看设计啊。",
        f"不是一句放心就完了，细节得对得上呢。",
        f"把使用场景想清楚，很多担心就能放下啦。",
    ]))
    lines.append(audience_line(facts, rng))
    lines.append(excited_line(rng))
    lines += price_lines(facts, rng)
    lines += urgency_lines(facts, rng)
    lines.append(cta_line(rng))
    return "".join(lines)


def build_short(product: Dict, points: List[str], facts: Dict, rng: random.Random) -> str:
    benefit = rng.choice(product["benefits"])
    pain = rng.choice(product["pains"])
    lines = [rng.choice([
        f"先问一句，{pain}是不是很烦？",
        f"有没有人，一遇到{pain}就想换款？",
        f"{pain}，是不是最影响体验？",
        f"买{product['name']}，先看你怕不怕{pain}。",
    ])]
    lines += calm_lines(product, rng)
    lines += point_lines(points, benefit, rng)
    lines.append(interaction_mid(rng))
    if rng.random() < 0.6:
        append_benefit(lines, benefit, rng)
    lines += price_lines(facts, rng)
    lines.append(audience_line(facts, rng))
    lines.append(excited_line(rng))
    lines += urgency_lines(facts, rng)
    lines.append(cta_line(rng))
    return "".join(lines)


def build_guide(product: Dict, points: List[str], facts: Dict, rng: random.Random) -> str:
    benefit = rng.choice(product["benefits"])
    name = product["name"]
    pain = rng.choice(product["pains"])
    audience = audience_of(facts, rng)
    lines = [rng.choice([
        f"买{name}最怕{pain}，是不是啊？先看三个标准。",
        f"{audience}被{pain}困扰，{name}到底怎么挑呢？",
        f"选{name}，是不是最怕{pain}没解决？",
        f"{pain}还没解决，是不是挑{name}都没底啊？",
        f"买{name}之前，先问自己一句，最怕{pain}吗？",
    ])]
    lines += calm_lines(product, rng)
    lines += point_lines(points, benefit, rng)
    lines.append(interaction_mid(rng))
    lines.append(rng.choice([
        f"按这三个标准去看，{name}就不容易选偏啦。",
        f"先看需求，再看细节，最后再决定价格吧。",
        f"别被一个卖点带走，整体匹配才重要呢。",
        f"选对场景，比单纯追参数更实用啊。",
    ]))
    lines.append(audience_line(facts, rng))
    lines += price_lines(facts, rng)
    lines.append(excited_line(rng))
    lines += urgency_lines(facts, rng)
    lines.append(cta_line(rng))
    return "".join(lines)


def build_empathy(product: Dict, points: List[str], facts: Dict, rng: random.Random) -> str:
    benefit = rng.choice(product["benefits"])
    pain = rng.choice(product["pains"])
    audience = audience_of(facts, rng)
    lines = [rng.choice([
        f"忙起来的时候被{pain}困扰，是不是特别消耗人啊？",
        f"有些小问题看着不大，但{pain}天天出现，是不是很烦？",
        f"不是说非买不可，是{pain}真的影响每天心情吧。",
        f"如果你也被{pain}困扰，是不是不想再将就了？",
        f"{audience}，是不是也受够了{pain}反复出现？",
    ])]
    lines += calm_lines(product, rng)
    lines += point_lines(points, benefit, rng)
    lines.append(interaction_mid(rng))
    lines.append(f"{audience}，是不是也想把这件事省心一点？")
    append_benefit(lines, benefit, rng)
    lines += price_lines(facts, rng)
    lines.append(excited_line(rng))
    lines += urgency_lines(facts, rng)
    lines.append(cta_line(rng))
    return "".join(lines)


BUILDERS = {
    "问答切入": build_qa,
    "场景故事": build_story,
    "成分材质讲解": build_ingredient,
    "对比测评": build_compare,
    "异议处理": build_objection,
    "短口播清单": build_short,
    "选购指南": build_guide,
    "共情种草": build_empathy,
}


def load_anchor_rows(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def anchor_samples(products: List[Dict], rows: List[Dict]) -> List[Dict]:
    product_names = {product["name"] for product in products}
    samples: List[Dict] = []
    for row in rows:
        facts = parse_prompt_facts(row["prompt"])
        if facts.get("product") not in product_names:
            continue
        product = next(item for item in products if item["name"] == facts["product"])
        samples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["output"]},
            ],
            "meta": {
                "product": product["name"],
                "category": product["category"],
                "variant": "anchor",
                "structure": row["structure"],
                "source": "human_anchor",
            },
        })
    return samples


def build_split(
    products: List[Dict],
    count: int,
    rng: random.Random,
    evaluator: LiveStreamEvaluator,
    anchors: List[Dict],
) -> Tuple[List[Dict], Dict]:
    per_product = max(1, count // len(products))
    samples = list(anchors[:count])
    seen_prompts = {sample["messages"][1]["content"] for sample in samples}
    seen_outputs = {sample["messages"][2]["content"] for sample in samples}
    failures: Counter = Counter()
    structure_counts: Counter = Counter(sample["meta"]["structure"] for sample in samples)
    attempts = 0
    max_attempts = count * 120
    structure_index = 0

    while len(samples) < count and attempts < max_attempts:
        for product in products:
            if len(samples) >= count:
                break
            made = sum(1 for sample in samples if sample["meta"]["product"] == product["name"])
            local_attempts = 0
            while made < per_product and local_attempts < 200:
                attempts += 1
                local_attempts += 1
                k = rng.choice([2, 3, min(4, len(product["selling_points"]))])
                k = max(2, min(k, len(product["selling_points"])))
                selling_points = rng.sample(product["selling_points"], k)
                duration = rng.choice(DURATIONS)
                audience = product.get("audience") if rng.random() < 0.72 else None
                variant = rng.choices(
                    ["none", "price", "stock", "promo", "price_stock", "price_promo"],
                    weights=[32, 22, 14, 12, 10, 10],
                    k=1,
                )[0]
                if variant in {"stock", "price_stock"} and not product.get("stock"):
                    variant = "price" if variant == "price_stock" else "none"
                if variant in {"promo", "price_promo"} and not product.get("promotion"):
                    variant = "price" if variant == "price_promo" else "none"
                prompt, facts = build_prompt(product, selling_points, duration, audience, variant)
                if prompt in seen_prompts:
                    continue
                structure = STRUCTURES[structure_index % len(STRUCTURES)]
                structure_index += 1
                output = BUILDERS[structure](product, selling_points, facts, rng)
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
                structure_counts[structure] += 1
                samples.append({
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": output},
                    ],
                    "meta": {
                        "product": product["name"],
                        "category": product["category"],
                        "variant": variant,
                        "structure": structure,
                        "source": "generated",
                    },
                })
                made += 1
        if len(samples) >= count:
            break

    audit = audit_rows(samples)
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
        "structure_counts": dict(structure_counts),
        "human_anchor_count": len(anchors),
        "template_audit": audit,
    }
    return samples, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/sft_v6")
    parser.add_argument("--train-size", type=int, default=600)
    parser.add_argument("--valid-size", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()

    with open(ROOT / "data" / "sft_v4" / "metadata.json", encoding="utf-8") as handle:
        v4_metadata = json.load(handle)
    products_by_name = {product["name"]: product for product in PRODUCTS}
    train_products = [products_by_name[name] for name in v4_metadata["train_products"]]
    valid_products = [products_by_name[name] for name in v4_metadata["valid_products"]]

    anchor_rows = load_anchor_rows(ROOT / "data" / "sft_v6_preview.jsonl")
    train_anchors = anchor_samples(train_products, anchor_rows)
    valid_anchors = anchor_samples(valid_products, anchor_rows)

    rng = random.Random(args.seed)
    evaluator = LiveStreamEvaluator()
    train_samples, train_stats = build_split(train_products, args.train_size, rng, evaluator, train_anchors)
    valid_samples, valid_stats = build_split(valid_products, args.valid_size, rng, evaluator, valid_anchors)
    if len(train_samples) < args.train_size * 0.95 or len(valid_samples) < args.valid_size * 0.95:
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
        "version": "sft-v6",
        "seed": args.seed,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "system_prompt": SYSTEM_PROMPT,
        "train_products": [product["name"] for product in train_products],
        "valid_products": [product["name"] for product in valid_products],
        "unseen_benchmark_overlap": sorted(training_products & unseen_products),
        "train": train_stats,
        "valid": valid_stats,
        "structures": STRUCTURES,
        "human_anchors": {
            "train": len(train_anchors),
            "valid": len(valid_anchors),
            "source": "data/sft_v6_preview.jsonl",
        },
        "split": "same product split as SFT-v4/SFT-v5; unseen benchmark remains fully held out",
        "validation_gate": "every reference passes all v3.2 targets; template audit compared against SFT-v4/v5",
        "template_gate": TEMPLATE_GATE,
        "template_gate_failures": {
            "train": template_gate_failures(train_stats["template_audit"]),
            "valid": template_gate_failures(valid_stats["template_audit"]),
        },
    }
    if metadata["unseen_benchmark_overlap"]:
        raise SystemExit("SFT-v6 training data overlaps the unseen benchmark")
    if any(metadata["template_gate_failures"].values()):
        raise SystemExit(f"SFT-v6 template audit failed: {metadata['template_gate_failures']}")
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
