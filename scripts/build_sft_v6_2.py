#!/usr/bin/env python3
"""Build SFT-v6.2: grounded references only.

SFT-v6.1 reached low template reuse but learned to invent product-specific
pains and benefits that were never in the prompt (e.g. "传输太慢" for a power
bank).  SFT-v6.2 keeps the duration-aware structures and template diversity,
but every reference line may only use facts from the prompt:

- selling points are spoken verbatim;
- pain talk becomes generic decision-process talk ("怕选错款", "挑花眼");
- benefit talk restates a supplied selling point instead of inventing a result;
- a lexical groundedness gate rejects any output that mentions a catalog
  pain/benefit phrase which is absent from the prompt.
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
from build_sft_v4 import PRODUCTS, build_prompt  # noqa: E402
from build_sft_v6 import anchor_samples, load_anchor_rows  # noqa: E402
from build_sft_v6_1 import (  # noqa: E402
    BANNED_SNIPPETS,
    DURATION_STRUCTURES,
    DURATIONS,
    STRUCTURES,
    _passes,
    audience_of,
    choose_structure,
    has_action,
    is_interactive,
    price_lines,
    split_sentences,
    urgency_lines,
)
from eval_pipeline import SYSTEM_PROMPT, TARGETS, LiveStreamEvaluator, parse_prompt_facts  # noqa: E402


# Shorter than v6.1 on purpose: long references made the model drift, drop
# selling points and leave the interaction band.
QUALITY_GATE = {
    "min_selling_point_coverage": 1.0,
    "min_emotion_progression": 3.5,
    "min_spoken_ratio": 0.025,
    "interactive_ratio": (0.33, 0.45),
    "min_sentences": {"30秒": 7, "1分钟": 9, "2分钟": 11},
    "max_sentences": {"30秒": 14, "1分钟": 16, "2分钟": 18},
    "max_chars": {"30秒": 240, "1分钟": 250, "2分钟": 280},
    "max_sentence_chars": 30,
    "max_interaction_ratio": 0.50,
}


def _catalog_lexicon() -> Dict[str, str]:
    """Map every catalog pain/benefit phrase to the product it belongs to."""
    lexicon: Dict[str, str] = {}
    for product in PRODUCTS:
        for phrase in list(product.get("pains") or []) + list(product.get("benefits") or []):
            if len(phrase) >= 3:
                lexicon.setdefault(phrase, product["name"])
    return lexicon


GROUNDING_LEXICON = _catalog_lexicon()

# SFT-v4's grounded (pain-free) train data sits at 0.074 unique sentences, so
# 0.07 is the realistic floor for grounded references. Uniqueness stays a
# diagnostic; model-level sampling diversity is judged by the evaluation.
TEMPLATE_GATE = {
    "min_unique_sentence_ratio": 0.07,
    "max_repeated_sentence_share": 0.97,
    "min_opener_unique_ratio": 0.45,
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


def groundedness_violations(prompt: str, output: str) -> List[str]:
    """Return catalog pain/benefit phrases used without prompt support."""
    return sorted(
        phrase
        for phrase in GROUNDING_LEXICON
        if phrase in output and phrase not in prompt
    )


LEADS = ["说个实在的，", "先别急着划走，", "我直说吧，", "今天不绕弯子，", "换句话说，", "我先说结论，", "不夸张地说，", "讲真的，", ""]


def with_lead(core: str, rng: random.Random) -> str:
    return rng.choice(LEADS) + core


def decision_question(product: Dict, facts: Dict, structure: str, rng: random.Random) -> str:
    """Ask about the decision, never about an unstated product defect."""
    name = product["name"]
    audience = audience_of(facts, rng)
    pools = {
        "问答切入": [
            f"买{name}，是不是最怕选错款？",
            f"挑{name}，是不是很容易挑花眼？",
            f"选{name}之前，你最在意哪一点？",
            f"同类产品这么多，{name}到底怎么挑？",
            f"{audience}选{name}，是不是经常拿不定主意？",
            f"买{name}，你最怕哪一步踩坑？",
            f"{name}到底值不值得选，心里有底吗？",
            f"挑{name}，是不是越看越纠结？",
        ],
        "场景故事": [
            f"有个{audience}上次问我，{name}该怎么选。",
            f"前两天有人来问，{name}买回去会不会不合适。",
            f"很多人买{name}，都是先看参数再看场景。",
            f"我身边不少人挑{name}，最怕的是买错方向。",
            f"有个姐妹说，选{name}比想象中难。",
            f"前几天聊到{name}，大家问题都差不多。",
            f"有个粉丝挑{name}挑了两周，还没定下来。",
            f"上次有人问我，{name}是不是越贵越好。",
        ],
        "成分材质讲解": [
            f"看{name}，是不是先看关键配置？",
            f"挑{name}，参数到底该怎么看？",
            f"{name}这类产品，先看哪几个点最有用？",
            f"买{name}之前，是不是该先把配置理清楚？",
            f"同类{name}参数差不多，差别到底在哪？",
            f"{name}的配置表，重点该看哪一行？",
            f"挑{name}，哪个参数最容易被忽略？",
            f"{name}好不好用，配置能看出多少？",
        ],
        "对比测评": [
            f"{name}和普通款比，差别该怎么看？",
            f"同样预算，{name}是不是还有更稳的选法？",
            f"买{name}，要不要先做个横向对比？",
            f"挑{name}，只看一个参数够不够？",
            f"{name}值不值得选，先看这几个差别。",
            f"{name}放在同类里，优势到底在哪？",
            f"换一款{name}，体验会差多少？",
            f"比来比去，{name}该比哪几项？",
        ],
        "异议处理": [
            f"买{name}有顾虑，是不是很正常？",
            f"有人担心{name}买回去不合适，是不是？",
            f"选{name}之前，心里是不是还有几个问号？",
            f"{name}到底适不适合自己，怎么判断？",
            f"对{name}有疑问，先别急着划走。",
            f"担心{name}用不上，这个顾虑很真实吧？",
            f"买{name}之前，先把担心说出来。",
            f"{name}是不是真需要，三句话帮你判断。",
        ],
        "短口播清单": [
            f"今天{name}就讲几个关键点。",
            f"{name}怎么选，直接说重点。",
            f"没时间做功课，{name}就看这几点。",
            f"今天把{name}的选择逻辑说清楚。",
            f"{name}值不值得看，三句话讲明白。",
            f"赶时间的姐妹，{name}听这三句就够。",
            f"{name}今天不铺开讲，只留干货。",
            f"三十秒讲{name}，能记住这几点就行。",
        ],
        "选购指南": [
            f"选{name}，是不是该先定自己的需求？",
            f"{name}怎么挑，顺序其实很重要。",
            f"买{name}，先看场景还是先看参数？",
            f"{name}的选购重点，今天一次说清。",
            f"挑{name}别急，先把判断标准立起来。",
            f"{name}适不适合你，先回答三个问题。",
            f"买{name}之前，这张清单可以先存下。",
            f"挑{name}有方法，按顺序看就不乱。",
        ],
        "共情种草": [
            f"选{name}这件事，是不是挺让人纠结？",
            f"买{name}来回对比，是不是很耗精力？",
            f"挑{name}挑到最后，是不是反而更没底？",
            f"{audience}买{name}，是不是也想少走点弯路？",
            f"选{name}不用硬扛，思路清楚就简单了。",
            f"买{name}这种决定，犹豫太正常了。",
            f"{name}挑不好，真的会影响每天心情吧？",
            f"谁的钱都不是大风刮来的，{name}更得选对。",
        ],
    }
    return with_lead(rng.choice(pools[structure]), rng)


def calm_line(product: Dict, rng: random.Random) -> str:
    name = product["name"]
    cores = [
        f"今天这款{name}，先按实际使用场景说。",
        f"今天先看{name}，把判断标准讲清楚。",
        f"这个{name}，今天只讲几个关键点。",
        f"今天把{name}讲透，先看需求怎么对。",
        f"今天聊{name}，重点看这几个卖点。",
        f"今天说{name}，先把选择思路理一理。",
        f"这个{name}，今天结合日常场景来说。",
        f"今天不绕弯子，{name}就看这几点。",
    ]
    return rng.choice(cores)


def context_lines(duration: str, rng: random.Random) -> List[str]:
    """Generic decision talk; no claim about the product itself.

    The first line always carries a pain-scene marker so the required
    "痛点场景" structure is covered without naming a product defect.
    """
    count = 1 if duration == "30秒" else 2
    pain_pool = [
        "买之前最怕选错，先把方向定下来。",
        "挑东西最怕买错，先看清需求再决定。",
        "选这类产品，最怕花了钱还不合适。",
        "买回去不合适，才是最闹心的事。",
        "很多人不是不会选，是怕选错方向。",
        "最怕的是跟风买，回家才发现用不上。",
        "买东西最怕冲动，先想清楚再下手。",
        "犹豫很正常，怕的就是买错款。",
        "选错一次，后面用着都不省心。",
        "最怕看着都差不多，买回去差别很大。",
        "买之前多想想，最怕的就是不合适。",
        "挑来挑去，最怕最后选了个不适合的。",
    ]
    generic_pool = [
        "参数看得再多，最后也要落回自己的场景。",
        "先把需求排个序，判断会快很多。",
        "不用急着下单，先把这几点看完。",
        "同类产品不少，关键还是看匹配。",
        "挑来挑去，其实就看几个核心点。",
        "别人说好不算数，适合自己的才重要。",
        "先想清楚怎么用，再决定买哪款。",
        "选东西这件事，顺序对了就省心。",
        "不追热闹，先把真实需求摆出来。",
        "参数是参考，场景才是答案。",
        "买之前多问一句，买之后少后悔一点。",
        "先别被价格带着走，需求排第一。",
        "选对方向，比多花预算更值。",
        "很多时候不是产品少，是标准没定。",
        "把使用频率想清楚，选择就不难了。",
    ]
    rng.shuffle(generic_pool)
    lines = [rng.choice(pain_pool)]
    if count > 1:
        lines += generic_pool[: count - 1]
    return lines


def point_lines(points: Sequence[str], rng: random.Random) -> List[str]:
    """Speak every supplied point verbatim in one short, robust pattern.

    v6.2's multi-position enumeration let the model drop point content
    ("第二项，还有呢") or repeat one point. SFT-v4's two-sentence rhythm is
    much more stable, so v6.2.1 goes back to it.
    """
    head = points[0]
    tail = "、".join(points[1:])
    if not tail:
        return [rng.choice([f"这款主打{head}。", f"核心就是{head}。"])]
    return [rng.choice([
        f"这款主打{head}。还有{tail}，都是重点。",
        f"先看{head}。再加上{tail}，方向就清楚了。",
        f"{head}是核心。{tail}也别忽略。",
        f"主推的是{head}，还有{tail}，一起记住。",
    ])]


def benefit_line(points: Sequence[str], rng: random.Random) -> str:
    """Restate a supplied selling point instead of inventing a benefit."""
    point = rng.choice(list(points))
    cores = [
        f"合在一起，{point}这一点，日常用着最实在吧。",
        f"落到生活里，就是{point}啊。",
        f"用起来之后，{point}，差别挺明显呢。",
        f"这不是堆参数，重点是{point}啦。",
        f"实际体验下来，{point}，挺实在吧。",
        f"说到底，{point}，才是每天能感受到的啊。",
        f"别小看{point}，用起来就知道值不值。",
        f"真正影响体验的，还是{point}这一点。",
    ]
    return rng.choice(cores)


def structure_bridge(product: Dict, points: Sequence[str], facts: Dict, structure: str, rng: random.Random) -> List[str]:
    name = product["name"]
    if structure == "场景故事":
        cores = [
            f"后来她才明白，选{name}得先看自己的场景。",
            f"听完我建议她，别只盯着一个参数。",
            f"这种时候，思路比盲目换款更重要。",
            f"把日常场景对上，选择就清楚多了。",
        ]
    elif structure == "成分材质讲解":
        cores = [
            "所以这些卖点不是分开看的，要放在一起判断。",
            "真正影响体验的，是这些细节怎么配合。",
            "别只盯一个参数，组合起来才有意义。",
            "看配置，归根到底还是看使用场景。",
        ]
    elif structure == "对比测评":
        cores = [
            "和普通款比，差别不只在参数，更在场景匹配。",
            "它不是看着高级，而是把需求接得更完整。",
            "对比完就明白，省心靠的是这些细节。",
            "先看卖点对不对得上，再谈值不值。",
        ]
    elif structure == "异议处理":
        cores = [
            "有顾虑很正常，对着卖点逐条确认就行。",
            "所以这个担心，可以落到具体配置上判断。",
            "不是一句放心就完了，细节得对得上。",
            f"把{name}的使用场景想清楚，很多顾虑就能放下。",
        ]
    elif structure == "选购指南":
        cores = [
            f"按场景和细节去看，{name}就不容易选偏。",
            "先看需求，再看参数，顺序别反。",
            "别被一个卖点带走，整体匹配才重要。",
            "选对人群和场景，比单纯追参数更实用。",
        ]
    elif structure == "共情种草":
        cores = [
            "不是让你将就，是想把选择这件事变简单一点。",
            "能少操一点心，日常就会轻松很多。",
            "买对一次，比反复试错省事多了。",
            "先把需求想明白，后面就不用反复纠结。",
        ]
    else:
        return []
    return [rng.choice(cores)]


def interaction_line(rng: random.Random, facts: Dict) -> str:
    audience = audience_of(facts, rng)
    cores = [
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
        "换作是你，会先看哪一点？",
        "这个顺序，大家平时会这样选吗？",
        "听到这里，心里有答案了吗？",
        "要是你，会怎么选？",
        "这个点，大家平时会留意吗？",
        "听到这里，是不是有点感觉了？",
        "家人们，这个顺序好记吗？",
        "姐妹们，平时是不是也这样挑？",
        "这个思路，大家能跟上吗？",
        "有同感的姐妹，扣个1我看看。",
    ]
    return rng.choice(cores)


def excited_line(rng: random.Random) -> str:
    cores = [
        "这个差别是真的明显啊。",
        "这个细节真的很加分呢。",
        "实际体验是真的不一样吧。",
        "这一步真的能少操很多心啊。",
        "说实话，这个设计真的很实用呢。",
        "用起来的感觉真的更顺吧。",
        "这个结果真的挺省心啊。",
        "每天都会用到的细节，真的很关键呢。",
        "这几个点放在一起，真的挺能打。",
        "听完是不是心里真的有点数了？",
        "这个组合，日常用起来真的省事。",
        "说实话，这个完成度真的挺高。",
    ]
    return rng.choice(cores)


def cta_line(rng: random.Random) -> str:
    cores = [
        "有需要的赶紧扣1，我按顺序给你留啊。",
        "想要的赶紧扣1，别错过这波啊。",
        "看中的马上扣1，我帮你确认吧。",
        "有需要的赶紧扣1，我按顺序安排呢。",
        "想了解的赶紧打想要，我给你留啊。",
        "需要的马上扣1，先到先安排吧。",
        "看中的赶紧扣1，我在这儿等你啊。",
        "想要的马上扣1，别拍错啦。",
        "拿不准就赶紧扣1，我帮你对一下需求。",
        "想细看的赶紧扣1，我按顺序给你讲。",
        "选不准的赶紧扣1，我帮你把场景对上。",
        "有问题的马上扣1，我一条条回你。",
    ]
    return rng.choice(cores)


def build_generated(product: Dict, points: List[str], facts: Dict, structure: str, rng: random.Random) -> str:
    duration = facts.get("duration") or "1分钟"
    lines = [decision_question(product, facts, structure, rng), calm_line(product, rng)]
    lines += context_lines(duration, rng)
    lines += point_lines(points, rng)
    lines.append(benefit_line(points, rng))
    lines += structure_bridge(product, points, facts, structure, rng)

    tail = price_lines(facts, rng) + [excited_line(rng)] + urgency_lines(facts, rng) + [cta_line(rng)]
    low, high = QUALITY_GATE["interactive_ratio"]
    max_sentences = QUALITY_GATE["max_sentences"][duration]
    max_chars = QUALITY_GATE["max_chars"][duration]
    used_interactions = {line for line in lines if is_interactive(line)}
    for _ in range(8):
        interactions = sum(1 for line in lines + tail if is_interactive(line))
        total = len(lines + tail)
        if interactions / max(total, 1) >= low:
            break
        if (interactions + 1) / max(total, 1) > high:
            break
        candidate = ""
        for _ in range(24):
            option = interaction_line(rng, facts)
            if option not in used_interactions and is_interactive(option):
                candidate = option
                break
        if not candidate:
            break
        used_interactions.add(candidate)
        if total >= max_sentences:
            context_count = 1 if duration == "30秒" else 2
            replaceable = [
                index for index in range(2, 2 + context_count)
                if not is_interactive(lines[index])
            ]
            if not replaceable:
                break
            lines[rng.choice(replaceable)] = candidate
        else:
            if sum(len(line) for line in lines + tail) >= max_chars:
                break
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
    if any(len(sentence) > QUALITY_GATE["max_sentence_chars"] for sentence in sentences):
        failed.append("sentence_too_long")
    if len(output) > QUALITY_GATE["max_chars"][duration]:
        failed.append("too_many_chars")
    if duration not in DURATION_STRUCTURES or structure not in DURATION_STRUCTURES[duration]:
        failed.append("duration_structure_mismatch")
    if not sentences or not has_action(sentences[-1]):
        failed.append("cta_not_last")
    if any(snippet in output for snippet in BANNED_SNIPPETS):
        failed.append("banned_phrase")
    if re.search(r"真的.*真的|直接.*直接", output):
        failed.append("repeated_intensifier")
    if groundedness_violations(prompt, output):
        failed.append("ungrounded_attribute")
    return sorted(set(failed))


def build_split(
    products: List[Dict],
    count: int,
    rng: random.Random,
    evaluator: LiveStreamEvaluator,
    anchors: List[Dict],
) -> Tuple[List[Dict], Dict]:
    per_product = max(1, -(-count // len(products)))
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
            while made < per_product and local_attempts < 400:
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
    generated_violations = {
        sample["messages"][2]["content"][:40]: groundedness_violations(
            sample["messages"][1]["content"], sample["messages"][2]["content"]
        )
        for sample in generated
    }
    generated_violations = {key: value for key, value in generated_violations.items() if value}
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
        "generated_groundedness_violations": len(generated_violations),
        "grounding_lexicon_size": len(GROUNDING_LEXICON),
        "template_audit": audit,
    }
    return samples, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/sft_v6_2")
    parser.add_argument("--version", default="sft-v6.2")
    parser.add_argument("--train-size", type=int, default=600)
    parser.add_argument("--valid-size", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261209)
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
    anchor_violations = sum(
        1
        for sample in train_samples + valid_samples
        if sample["meta"]["source"] == "human_anchor"
        and groundedness_violations(sample["messages"][1]["content"], sample["messages"][2]["content"])
    )
    metadata = {
        "version": args.version,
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
        "target_interaction_ratio": QUALITY_GATE["interactive_ratio"],
        "quality_gate": QUALITY_GATE,
        "banned_snippets": BANNED_SNIPPETS,
        "human_anchors": {
            "train": len(train_anchors),
            "valid": len(valid_anchors),
            "source": "data/sft_v6_preview.jsonl",
            "groundedness_policy": "human-reviewed anchors are kept verbatim; the 20 anchors mention product-consistent scene detail and are exempt from the lexical gate",
            "groundedness_violations": anchor_violations,
        },
        "grounding": {
            "policy": "generated references may only use prompt facts; pain talk is generic decision talk and benefits restate supplied selling points",
            "lexicon_size": len(GROUNDING_LEXICON),
            "lexicon": sorted(GROUNDING_LEXICON),
            "generated_violations": train_stats["generated_groundedness_violations"] + valid_stats["generated_groundedness_violations"],
        },
        "split": "same product split as SFT-v4/SFT-v5/SFT-v6/v6.1; unseen benchmark remains fully held out",
        "validation_gate": "all targets + exact selling points + grounded attributes + duration/structure match + fixed CTA + sentence-count/chars caps",
        "template_gate": TEMPLATE_GATE,
        "template_gate_failures": {
            "train": template_gate_failures(train_stats["template_audit"]),
            "valid": template_gate_failures(valid_stats["template_audit"]),
        },
    }
    if metadata["unseen_benchmark_overlap"]:
        raise SystemExit("SFT-v6.2 training data overlaps the unseen benchmark")
    if any(metadata["template_gate_failures"].values()):
        raise SystemExit(f"SFT-v6.2 template audit failed: {metadata['template_gate_failures']}")
    if metadata["grounding"]["generated_violations"]:
        raise SystemExit("SFT-v6.2 generated references still contain ungrounded attributes")
    present_structures = {
        row["meta"]["structure"]
        for split in (train_samples, valid_samples)
        for row in split
        if row["meta"]["source"] == "generated"
    }
    if present_structures != set(STRUCTURES):
        raise SystemExit(f"SFT-v6.2 is missing structures: {set(STRUCTURES) - present_structures}")
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: metadata[key] for key in ("version", "train", "valid", "grounding")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
