#!/usr/bin/env python3
"""Build SFT-v6.1 with duration-aware structures and strict reference lint.

The 20 human-reviewed anchors from SFT-v6 are kept. Generated references use a
shared beat order so that every selling point is spoken, the interaction ratio
stays in range, and emotion moves from calm to excited to urgent before a fixed
call to action.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_templates import audit_rows  # noqa: E402
from build_sft_v4 import PRODUCTS, build_prompt, evaluate_reference  # noqa: E402
from eval_pipeline import (  # noqa: E402
    INTERACTIVE_WORDS,
    SYSTEM_PROMPT,
    TARGETS,
    LiveStreamEvaluator,
    _normalize,
    parse_prompt_facts,
)
from build_sft_v6 import (  # noqa: E402
    TEMPLATE_GATE,
    load_anchor_rows,
    anchor_samples,
    template_gate_failures,
)


DURATIONS = ["30秒", "1分钟", "2分钟"]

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

# 30 seconds must stay direct. Longer slots can carry comparison and guidance.
DURATION_STRUCTURES = {
    "30秒": ["短口播清单", "问答切入", "共情种草", "场景故事"],
    "1分钟": ["问答切入", "场景故事", "成分材质讲解", "对比测评", "异议处理", "共情种草"],
    "2分钟": ["成分材质讲解", "对比测评", "异议处理", "选购指南", "场景故事", "共情种草"],
}

TARGET_INTERACTION_RATIO = (0.30, 0.48)

QUALITY_GATE = {
    "min_selling_point_coverage": 1.0,
    "min_emotion_progression": 4.5,
    "min_spoken_ratio": 0.025,
    "interactive_ratio": TARGET_INTERACTION_RATIO,
    "min_sentences": {"30秒": 8, "1分钟": 10, "2分钟": 12},
    "max_sentences": {"30秒": 14, "1分钟": 18, "2分钟": 22},
    "max_interaction_ratio": 0.50,
}

BANNED_SNIPPETS = [
    "优点和边界",
    "适合什么人吧",
    "先看三个标准",
    "按这三个标准",
    "直播间还有同感的姐妹",
    "这种场景是不是很常见呢",
    "想要这个规格的",
    "链接挂上啦",
]

SENTENCE_RE = re.compile(r"[^。！？!?]+[。！？!?]?")


def split_sentences(text: str) -> List[str]:
    return [match.group(0).strip() for match in SENTENCE_RE.finditer(text) if match.group(0).strip()]


def is_interactive(sentence: str) -> bool:
    normalized = _normalize(sentence)
    return any(word in normalized for word in INTERACTIVE_WORDS)


def has_action(sentence: str) -> bool:
    return bool(re.search(r"扣1|打想要|下单|拍下|链接|购物车|赶紧|马上", sentence))


def join_points(points: Sequence[str], rng: random.Random) -> str:
    if len(points) <= 1:
        return points[0] if points else ""
    if len(points) > 2:
        return "、".join(points)
    return rng.choice(["、", "和", "还有"]).join(points)


def audience_of(facts: Dict, rng: random.Random) -> str:
    return facts.get("audience") or rng.choice(["姐妹们", "家人们", "姐妹", "大家"])


def calm_line(product: Dict, pain: str, rng: random.Random) -> str:
    name = product["name"]
    return rng.choice([
        f"今天这款{name}，先按实际使用场景说。",
        f"今天先看{name}，先从{pain}这个场景说。",
        f"这个{name}，今天只讲几个关键点。",
        f"今天把{name}讲透，先看{pain}怎么处理。",
        f"先看{name}，今天按真实体验拆。",
        f"今天聊{name}，重点看{pain}有没有改善。",
        f"这款{name}，今天从最常用的场景说起。",
        f"今天说{name}，先把{pain}这件事讲清楚。",
        f"今天不绕弯，{name}就看日常用着顺不顺。",
        f"这个{name}，今天结合{pain}来说。",
    ])


def pain_question(product: Dict, facts: Dict, structure: str, pain: str, rng: random.Random) -> str:
    audience = audience_of(facts, rng)
    name = product["name"]
    pools = {
        "问答切入": [
            f"有没有{audience}，也被{pain}困扰过？",
            f"{audience}遇到{pain}，是不是特别烦？",
            f"选{name}之前，先问一句，{pain}是不是很难忽略？",
            f"{pain}这件事，是不是很多人都踩过坑？",
        ],
        "场景故事": [
            f"有个{audience}跟我说，{pain}总是反复，是不是特别折腾？",
            f"平时不觉得，真遇到{pain}，是不是很影响体验？",
            f"本来想省点事，结果{pain}反而更烦，是不是？",
            f"{audience}，是不是最怕{pain}一直没解决？",
        ],
        "成分材质讲解": [
            f"挑{name}，是不是先看{pain}有没有被解决？",
            f"买{name}之前，{pain}这个细节是不是很容易被忽略？",
            f"{audience}被{pain}困扰，选{name}是不是很没底？",
            f"说个实在的，{pain}是不是很影响体验？",
        ],
        "对比测评": [
            f"普通款用了一阵，{pain}又回来了，是不是很无奈？",
            f"以前买{name}，是不是也踩过{pain}的坑？",
            f"同样花钱，有的{name}一用就别扭，是不是很亏？",
            f"买{name}总遇到{pain}，是不是还没找到对的路子？",
        ],
        "异议处理": [
            f"评论区总有人问，{pain}是不是很难处理？",
            f"买{name}之前，大家最担心的就是{pain}，是不是？",
            f"有人担心{pain}，这个顾虑是不是很正常？",
            f"{pain}这个问题，是不是一直没解决？",
        ],
        "短口播清单": [
            f"{audience}，{pain}是不是很影响体验？",
            f"先问一句，{pain}是不是很烦？",
            f"买{name}，先看你怕不怕{pain}。",
            f"{pain}，是不是最影响使用感受？",
        ],
        "选购指南": [
            f"挑{name}，是不是先看{pain}怎么解决？",
            f"{audience}被{pain}困扰，{name}到底怎么挑？",
            f"选{name}，是不是最怕{pain}没解决？",
            f"买{name}之前，是不是先把{pain}这个问题想清楚？",
        ],
        "共情种草": [
            f"{audience}，{pain}反复出现，是不是挺消耗人？",
            f"有些小问题看着不大，但{pain}天天出现，是不是很烦？",
            f"不是说非买不可，是{pain}已经影响每天心情，是不是？",
            f"{audience}，是不是也受够了{pain}反复出现？",
        ],
    }
    return rng.choice(pools[structure])


def context_lines(pain: str, duration: str, rng: random.Random) -> List[str]:
    count = 1 if duration == "30秒" else 2
    pool = [
        f"尤其是{pain}，碰上一次就够烦啦。",
        f"遇到{pain}，才知道这个细节多重要啊。",
        f"{pain}这件事，不只影响体验，也影响心情呢。",
        f"很多人不是不会选，是没把{pain}想明白啊。",
        f"平时最容易被忽略的，就是{pain}带来的麻烦吧。",
        f"{pain}拖得越久，换款时越容易反复踩坑啊。",
        f"这类问题看着小，真正麻烦的是{pain}一直反复呢。",
        f"先把{pain}说透，后面的判断就简单啦。",
        f"说到底，大家想解决的就是{pain}啊。",
        f"不是非要折腾，是{pain}确实影响日常吧。",
        f"很多人买完才发现，{pain}根本没解决呢。",
        f"真正用起来，{pain}比参数更容易被感受到啊。",
    ]
    rng.shuffle(pool)
    return pool[:count]


def structure_bridge(product: Dict, points: Sequence[str], facts: Dict, structure: str, pain: str, rng: random.Random) -> List[str]:
    name = product["name"]
    audience = audience_of(facts, rng)
    if structure == "场景故事":
        return [rng.choice([
            f"后来她才明白，选{name}得先看场景。",
            f"听完我建议她，别只看一个参数。",
            f"这种时候，思路比盲目换款更重要。",
            f"把日常场景对上，选择就清楚多了。",
        ])]
    if structure == "成分材质讲解":
        return [rng.choice([
            f"所以这些卖点不是分开看的，要放在一起判断。",
            f"真正影响体验的，是这些细节怎么配合。",
            f"别只盯一个参数，组合起来才有意义。",
            f"看材质和配方，归根到底还是看使用感受。",
        ])]
    if structure == "对比测评":
        return [rng.choice([
            f"和普通款比，差别不只在参数，更在每天用起来顺不顺手。",
            f"它不是看着高级，而是把常见场景接得更完整。",
            f"对比完就明白，省心靠的是这些细节。",
            f"老问题能不能少一点，才是对比的重点。",
        ])]
    if structure == "异议处理":
        return [rng.choice([
            f"针对{pain}，它的处理方式是说清楚的，不用靠猜。",
            f"所以这个担心，可以落到具体设计上判断。",
            f"不是一句放心就完了，细节得对得上。",
            f"把{name}的使用场景想清楚，很多顾虑就能放下。",
        ])]
    if structure == "选购指南":
        return [rng.choice([
            f"按场景和细节去看，{name}就不容易选偏。",
            f"先看需求，再看使用细节，顺序别反。",
            f"别被一个卖点带走，整体匹配才重要。",
            f"选对人群和场景，比单纯追参数更实用。",
        ])]
    if structure == "共情种草":
        return [rng.choice([
            f"不是让你将就，是想把{pain}这件事省心一点。",
            f"能少操一点心，日常就会轻松很多。",
            f"这种改善不夸张，但每天都能感受到。",
            f"先把最烦的点解决，体验自然就上来了。",
        ])]
    return []


def point_lines(points: Sequence[str], rng: random.Random) -> List[str]:
    """Speak every supplied point verbatim, in one of four sentence rhythms."""
    style = rng.choice(["ordinal", "detail", "direct", "pair"])
    lines: List[str] = []
    if style == "ordinal":
        openers = [
            ["第一", "第一个点", "先看第一点"],
            ["第二", "第二个点", "再看第二点"],
            ["第三", "第三个点", "还有第三点"],
            ["第四", "第四个点", "接着看第四点"],
        ]
        lines = [f"{rng.choice(openers[index])}，{point}啊。" for index, point in enumerate(points)]
    elif style == "detail":
        prefixes = [
            ["先说", "先讲", "第一项"],
            ["再看", "接着看", "第二项"],
            ["还有", "另外看", "第三项"],
            ["补充一个", "再看一点", "第四项"],
        ]
        lines = [f"{rng.choice(prefixes[index])}，{point}呢。" for index, point in enumerate(points)]
    elif style == "direct":
        suffixes = [
            ["先说清楚", "这点很关键", "先记住"],
            ["也别忘了", "同样重要", "细节在这里"],
            ["这个细节也在", "一起看", "不要漏掉"],
            ["还有一点", "再补充一个", "再补充一句"],
        ]
        lines = [f"{point}，{rng.choice(suffixes[index])}啊。" for index, point in enumerate(points)]
    else:
        for index, point in enumerate(points):
            if index == 0:
                lines.append(f"核心是{point}啊。")
            elif index == len(points) - 1:
                lines.append(f"再加上{point}，日常场景就接住了呢。")
            else:
                lines.append(f"{point}也不能少啊。")
    return lines


def benefit_line(benefit: str, rng: random.Random) -> str:
    return rng.choice([
        f"合在一起，{benefit}，日常用着省心吧。",
        f"落到生活里，就是{benefit}啊。",
        f"用起来之后，{benefit}，差别挺明显呢。",
        f"这不是堆参数，重点是{benefit}啦。",
        f"实际体验下来，{benefit}，挺实在吧。",
        f"说到底，{benefit}，才是每天能感受到的啊。",
    ])


def interaction_line(rng: random.Random, facts: Dict) -> str:
    audience = audience_of(facts, rng)
    return rng.choice([
        "这一点，姐妹们平时会注意吗？",
        f"{audience}，是不是说到你的使用习惯了？",
        "姐妹们选这类产品，最看重哪一点？",
        "听到这里，有没有同感？",
        "这种细节，是不是很容易被忽略？",
        "家人们会先看参数，还是先看场景？",
        "家人们，这个区别够明显吗？",
        "姐妹们，这样讲清楚了吗？",
        "有没有人跟我一样，最在意这一点？",
        "这个判断方法，姐妹们觉得实用吗？",
    ])


def price_lines(facts: Dict, rng: random.Random) -> List[str]:
    price = facts.get("price")
    original = facts.get("original_price")
    promotions = [str(item) for item in (facts.get("promotion") or []) if item]
    lines: List[str] = []
    if price is not None and original is not None:
        lines.append(rng.choice([
            f"原价{original:g}元，直播间{price:g}元啊。",
            f"到手{price:g}元，平时要{original:g}元呢。",
            f"直播价{price:g}元，原价{original:g}元吧。",
            f"现在{price:g}元，原价{original:g}元啊。",
        ]))
    elif price is not None:
        lines.append(rng.choice([
            f"直播间{price:g}元啊。",
            f"到手价{price:g}元呢。",
            f"这波价格{price:g}元吧。",
        ]))
    elif promotions:
        lines.append(rng.choice([
            f"直播间活动是{promotions[0]}啊。",
            f"今天的优惠是{promotions[0]}呢。",
            f"这次优惠内容就是{promotions[0]}啦。",
        ]))
    else:
        lines.append(rng.choice([
            "价格以直播间为准，先看规格啊。",
            "具体价格看直播间，别急着拍啊。",
            "价格按直播间显示，先确认需求吧。",
        ]))

    non_urgent = [item for item in promotions if not re.search(r"限时|倒计时|最后|半价|秒杀|抢完", item)]
    if non_urgent and price is not None:
        lines.append(rng.choice([
            f"另外还有{non_urgent[0]}啊。",
            f"这次也带{non_urgent[0]}呢。",
            f"活动里还有{non_urgent[0]}啦。",
        ]))
    return lines


def urgency_lines(facts: Dict, rng: random.Random) -> List[str]:
    stock = facts.get("stock")
    unit = facts.get("stock_unit") or "单"
    promotions = [str(item) for item in (facts.get("promotion") or []) if item]
    urgent_promo = any(re.search(r"限时|倒计时|最后|半价|秒杀|抢完", item) for item in promotions)
    if stock is not None:
        return [rng.choice([
            f"最后{stock}{unit}，卖完这一波就停啦。",
            f"库存只剩{stock}{unit}，拍完就结束啊。",
            f"只剩{stock}{unit}，手慢就拍不到呢。",
            f"最后{stock}{unit}，错过就要等下一波啦。",
        ])]
    if urgent_promo:
        return [rng.choice([
            "限时优惠已经进入倒计时啦。",
            "这波限时活动正在倒计时，别拖啊。",
            "限时优惠到点就结束，看中就趁现在吧。",
            "活动时间不多，先看规格再决定呢。",
        ])]
    return []


def excited_line(rng: random.Random) -> str:
    return rng.choice([
        "这个差别是真的明显啊。",
        "这个细节真的很加分呢。",
        "实际体验是真的不一样吧。",
        "这一步真的能少操很多心啊。",
        "说实话，这个设计真的很实用呢。",
        "用起来的感觉真的更顺吧。",
        "这个结果真的挺省心啊。",
        "每天都会用到的细节，真的很关键呢。",
    ])


def cta_line(rng: random.Random) -> str:
    return rng.choice([
        "有需要的赶紧扣1，我按顺序给你留啊。",
        "想要的赶紧扣1，别错过这波啊。",
        "看中的马上扣1，我帮你确认吧。",
        "有需要的赶紧扣1，我按顺序安排呢。",
        "想了解的赶紧打想要，我给你留啊。",
        "需要的马上扣1，先到先安排吧。",
        "看中的赶紧扣1，我在这儿等你啊。",
        "想要的马上扣1，别拍错啦。",
    ])


def build_generated(product: Dict, points: List[str], facts: Dict, structure: str, rng: random.Random) -> str:
    benefit = rng.choice(product["benefits"])
    pain = rng.choice(product["pains"])
    duration = facts.get("duration") or "1分钟"
    lines = [pain_question(product, facts, structure, pain, rng), calm_line(product, pain, rng)]
    lines += context_lines(pain, duration, rng)
    lines += point_lines(points, rng)
    lines.append(benefit_line(benefit, rng))
    lines += structure_bridge(product, points, facts, structure, pain, rng)

    tail = price_lines(facts, rng) + [excited_line(rng)] + urgency_lines(facts, rng) + [cta_line(rng)]
    used_interactions = {line for line in lines if is_interactive(line)}
    for _ in range(3):
        ratio = sum(1 for line in lines + tail if is_interactive(line)) / max(len(lines + tail), 1)
        if ratio >= TARGET_INTERACTION_RATIO[0]:
            break
        for _ in range(12):
            candidate = interaction_line(rng, facts)
            if candidate not in used_interactions:
                break
        used_interactions.add(candidate)
        insert_at = max(3, len(lines) - rng.randint(0, 2))
        lines.insert(insert_at, candidate)
    return "".join(lines + tail)


def quality_failures(
    evaluator: LiveStreamEvaluator,
    prompt: str,
    output: str,
    facts: Dict,
    structure: str,
) -> List[str]:
    metrics = evaluator.evaluate_single(output, prompt, facts=facts)
    failed = [key for key in TARGETS if not _passes(key, metrics[key])]
    points = facts.get("selling_points") or []
    if any(point not in output for point in points):
        failed.append("exact_selling_points")
    if metrics["selling_point_coverage"] < QUALITY_GATE["min_selling_point_coverage"]:
        failed.append("selling_point_coverage_strict")
    if metrics["emotion_progression"] < QUALITY_GATE["min_emotion_progression"]:
        failed.append("emotion_progression_strict")
    if metrics["spoken_ratio"] < QUALITY_GATE["min_spoken_ratio"]:
        failed.append("spoken_ratio_strict")
    low, high = QUALITY_GATE["interactive_ratio"]
    if not low <= metrics["interactive_sentence_ratio"] <= high:
        failed.append("interactive_ratio_strict")
    sentences = split_sentences(output)
    duration = facts.get("duration") or "1分钟"
    if len(sentences) < QUALITY_GATE["min_sentences"][duration]:
        failed.append("too_short")
    if len(sentences) > QUALITY_GATE["max_sentences"][duration]:
        failed.append("too_long")
    if duration not in DURATION_STRUCTURES or structure not in DURATION_STRUCTURES[duration]:
        failed.append("duration_structure_mismatch")
    if not sentences or not has_action(sentences[-1]):
        failed.append("cta_not_last")
    if any(snippet in output for snippet in BANNED_SNIPPETS):
        failed.append("banned_phrase")
    if re.search(r"真的.*真的|直接.*直接", output):
        failed.append("repeated_intensifier")
    return sorted(set(failed))


def _passes(key: str, value: float) -> bool:
    spec = TARGETS[key]
    if "lower" in spec and value < spec["lower"]:
        return False
    if "upper" in spec and value > spec["upper"]:
        return False
    return True


def choose_structure(duration: str, structure_counts: Counter, rng: random.Random) -> str:
    allowed = DURATION_STRUCTURES[duration]
    minimum = min(structure_counts[name] for name in allowed)
    candidates = [name for name in allowed if structure_counts[name] <= minimum + 2]
    return rng.choice(candidates)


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
    attempts = 0
    max_attempts = count * 200
    generated_structure_counts: Counter = Counter()

    while len(samples) < count and attempts < max_attempts:
        for product in products:
            if len(samples) >= count:
                break
            made = sum(1 for sample in samples if sample["meta"]["product"] == product["name"])
            local_attempts = 0
            while made < per_product and local_attempts < 300:
                attempts += 1
                local_attempts += 1
                k = rng.choice([2, 3, min(4, len(product["selling_points"]))])
                k = max(2, min(k, len(product["selling_points"])))
                selling_points = rng.sample(product["selling_points"], k)
                duration = rng.choice(DURATIONS)
                structure = choose_structure(duration, generated_structure_counts, rng)
                audience = product.get("audience") if rng.random() < 0.72 else None
                variant = rng.choices(
                    ["none", "price", "stock", "promo", "price_stock", "price_promo"],
                    weights=[30, 24, 14, 12, 10, 10],
                    k=1,
                )[0]
                if variant in {"stock", "price_stock"} and not product.get("stock"):
                    variant = "price" if variant == "price_stock" else "none"
                if variant in {"promo", "price_promo"} and not product.get("promotion"):
                    variant = "price" if variant == "price_promo" else "none"
                prompt, structured = build_prompt(product, selling_points, duration, audience, variant)
                if prompt in seen_prompts:
                    continue
                facts = parse_prompt_facts(prompt, structured)
                output = build_generated(product, selling_points, facts, structure, rng)
                if output in seen_outputs:
                    continue
                failed = quality_failures(evaluator, prompt, output, facts, structure)
                if failed:
                    failures.update(failed)
                    continue
                seen_prompts.add(prompt)
                seen_outputs.add(output)
                generated_structure_counts[structure] += 1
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
                        "duration": duration,
                        "source": "generated",
                    },
                })
                made += 1
        if len(samples) >= count:
            break

    audit = audit_rows(samples)
    generated = [sample for sample in samples if sample["meta"]["source"] == "generated"]
    duration_counts = Counter(sample["meta"].get("duration") for sample in generated)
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
        "structure_counts": dict(Counter(sample["meta"]["structure"] for sample in samples)),
        "generated_structure_counts": dict(generated_structure_counts),
        "duration_counts": dict(duration_counts),
        "human_anchor_count": len(anchors),
        "template_audit": audit,
    }
    return samples, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/sft_v6_1")
    parser.add_argument("--train-size", type=int, default=600)
    parser.add_argument("--valid-size", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261208)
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
        "version": "sft-v6.1",
        "seed": args.seed,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "system_prompt": SYSTEM_PROMPT,
        "train_products": [product["name"] for product in train_products],
        "valid_products": [product["name"] for product in valid_products],
        "unseen_benchmark_overlap": sorted(training_products & unseen_products),
        "train": train_stats,
        "valid": valid_stats,
        "structures": STRUCTURES,
        "duration_structures": DURATION_STRUCTURES,
        "target_interaction_ratio": TARGET_INTERACTION_RATIO,
        "quality_gate": QUALITY_GATE,
        "banned_snippets": BANNED_SNIPPETS,
        "human_anchors": {
            "train": len(train_anchors),
            "valid": len(valid_anchors),
            "source": "data/sft_v6_preview.jsonl",
        },
        "split": "same product split as SFT-v4/SFT-v5/SFT-v6; unseen benchmark remains fully held out",
        "validation_gate": "all targets + exact selling points + duration/structure match + fixed CTA + strict emotion/interaction/spoken ranges",
        "template_gate": TEMPLATE_GATE,
        "template_gate_failures": {
            "train": template_gate_failures(train_stats["template_audit"]),
            "valid": template_gate_failures(valid_stats["template_audit"]),
        },
    }
    if metadata["unseen_benchmark_overlap"]:
        raise SystemExit("SFT-v6.1 training data overlaps the unseen benchmark")
    if any(metadata["template_gate_failures"].values()):
        raise SystemExit(f"SFT-v6.1 template audit failed: {metadata['template_gate_failures']}")
    present_structures = {
        row["meta"]["structure"]
        for split in (train_samples, valid_samples)
        for row in split
        if row["meta"]["source"] == "generated"
    }
    if present_structures != set(STRUCTURES):
        raise SystemExit(f"SFT-v6.1 is missing structures: {set(STRUCTURES) - present_structures}")
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
