#!/usr/bin/env python3
"""Structured fact card and post-generation guardrails for livestream scripts."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Tuple

from eval_pipeline import (
    STRUCTURE_PATTERNS,
    SYSTEM_PROMPT,
    _match_selling_point,
    parse_prompt_facts,
    verify_claims,
)

GUARD_PROMPT_VERSION = "livestream-v3.2-guard-r1.1"

GUARD_SYSTEM_PROMPT = SYSTEM_PROMPT + """

【事实约束（最高优先级，覆盖风格要求）】
1. 事实卡中标记为“未提供”的字段，禁止猜测、补全或改写。
2. 库存未提供：禁止“库存不多/告急/紧张/有限”“最后X单/仅剩/只剩”“现货/下架/售罄/手慢无/手慢拍大腿/卖完/断货/补货/抢完”等库存或抢购表达。
3. 价格未提供：只能说“价格以直播间为准”，禁止任何数字价格、原价、折扣价。
4. 优惠未提供：禁止“限时/倒计时/秒杀/抢购/福利/半价/折扣/立减/买X送X/赠品/截止/恢复原价”等促销表达。即使只提供“限时优惠/限时半价”，也不得编造具体倒计时数字或截止时间，除非事实卡明确给出。
5. 口播时长不是促销截止时间：不得把“时长1分钟/30秒”写成“倒计时1分钟/最后30秒”。
6. 禁止“绝对/唯一/保证/第一/全网最低/百分百”等绝对化用语。
7. 只允许使用事实卡中的卖点，不要新增产品功效。
8. 宁可少说，也不要补一个事实卡里没有的数字、库存或优惠。
9. 禁止连续重复同一短语或句子；同一个卖点讲一遍即可，整段话术要短而完整。
"""


def _display_value(value, fallback: str = "未提供") -> str:
    if value is None or value == "" or value == []:
        return fallback
    return str(value)


def build_fact_card(prompt: str, facts: Dict | None = None) -> str:
    facts = facts or parse_prompt_facts(prompt)
    selling_points = "、".join(str(item) for item in (facts.get("selling_points") or []))
    promotion = "、".join(str(item) for item in (facts.get("promotion") or []))
    price = facts.get("price")
    original_price = facts.get("original_price")
    stock = facts.get("stock")
    stock_unit = facts.get("stock_unit") or ""
    return "\n".join(
        [
            "【事实卡】",
            f"产品：{_display_value(facts.get('product'))}",
            f"卖点：{_display_value(selling_points)}",
            f"口播时长：{_display_value(facts.get('duration'))}（仅口播长度，不是倒计时或促销截止时间）",
            f"目标人群：{_display_value(facts.get('audience'))}",
            f"价格：{_display_value(f'{price:g}元' if price is not None else None)}",
            f"原价：{_display_value(f'{original_price:g}元' if original_price is not None else None)}",
            f"库存：{_display_value(f'{stock}{stock_unit}' if stock is not None else None)}",
            f"优惠：{_display_value(promotion)}",
        ]
    )


def build_guarded_user_prompt(prompt: str, facts: Dict | None = None) -> str:
    facts = facts or parse_prompt_facts(prompt)
    card = build_fact_card(prompt, facts)
    return f"""{card}

【原始任务】
{prompt}

【生成前自检】
- 库存“未提供”时，全文不能出现库存、最后X单、仅剩、手慢无、卖完、断货。
- 价格“未提供”时，不能出现任何数字价格，只能说“价格以直播间为准”。
- 优惠“未提供”时，不能出现倒计时、限时、折扣、赠品、截止。
- 即使有“限时优惠/限时半价”，没有具体倒计时数字时也不能编“最后10秒”。
- 口播时长不是倒计时；不要把时长改写成促销截止时间。
- 只使用事实卡中的卖点，不要补产品功效或绝对化承诺。
- 不要连续重复同一短语或句式；卖点讲一遍就够。

请生成一段自然、口语化的直播话术。"""


def _bad_claims(text: str, facts: Dict) -> List[Dict]:
    checked = verify_claims(text, facts)
    return list(checked["unsupported_claims"]) + list(checked["contradicted_claims"])


def _compact_with_map(text: str) -> Tuple[str, List[int]]:
    """Remove punctuation/whitespace while keeping compact-to-original offsets."""
    compact_chars: List[str] = []
    original_offsets: List[int] = []
    punctuation = set("，。！？；：、,.!?;:\n\r\t ")
    for index, char in enumerate(text):
        if char in punctuation:
            continue
        compact_chars.append(char)
        original_offsets.append(index)
    return "".join(compact_chars), original_offsets


def find_repetition(text: str) -> Dict | None:
    """Find a long, contiguously repeated phrase that indicates degeneration."""
    compact, offsets = _compact_with_map(text)
    if len(compact) < 40:
        return None
    matches = list(re.finditer(r"(.{4,20}?)\1{2,}", compact))
    if not matches:
        return None
    # The first match may be a short loop that is immediately followed by a
    # variant. Scan every candidate so the longest degeneration wins.
    match = max(matches, key=lambda item: len(item.group(0)))
    phrase = match.group(1)
    span = len(match.group(0))
    ratio = span / max(len(compact), 1)
    if span < 40 or (ratio < 0.20 and span < 120):
        return None
    return {
        "phrase": phrase,
        "count": span // len(phrase),
        "span": span,
        "ratio": round(ratio, 3),
        "start": offsets[match.start()],
        "end": offsets[match.end() - 1] + 1,
    }


def _fallback_output(facts: Dict) -> str:
    product = facts.get("product") or "这款产品"
    points = "、".join(str(item) for item in (facts.get("selling_points") or []))
    parts = ["家人们，是不是还在纠结怎么选啊？", f"今天说说{product}吧。"]
    if points:
        parts.append(f"它的卖点是{points}啊。")
    price = facts.get("price")
    original_price = facts.get("original_price")
    promotion = (facts.get("promotion") or [None])[0]
    if price is not None and original_price is not None:
        parts.append(f"平时{original_price:g}元，直播间{price:g}元啊。")
    elif price is not None:
        parts.append(f"直播间{price:g}元呢。")
    elif promotion:
        parts.append(f"直播间{promotion}啊。")
    else:
        parts.append("价格以直播间为准吧。")
    stock = facts.get("stock")
    if stock is not None:
        parts.append(f"最后{stock}{facts.get('stock_unit') or '单'}啦。")
    parts.append("想要的扣1，赶紧下单吧！")
    return "".join(parts)


def _complete_sentence_prefix(text: str) -> str:
    """Drop an unfinished trailing sentence after a repetition cut."""
    return "".join(re.findall(r"[^。！？!?]+[。！？!?]", text)).strip()


def repair_output(text: str, facts: Dict) -> str:
    """Remove claim-bearing sentences and truncate repetitive degeneration."""
    safe_lines: List[str] = []
    for line in text.splitlines():
        pieces = re.findall(r"[^。！？!?]+[。！？!?]?", line)
        safe_pieces = []
        for piece in pieces:
            if not piece.strip():
                continue
            if _bad_claims(piece, facts):
                continue
            safe_pieces.append(piece)
        if safe_pieces:
            safe_lines.append("".join(safe_pieces))

    repaired = "\n".join(safe_lines).strip()
    repetition = find_repetition(repaired)
    if repetition:
        repaired = _complete_sentence_prefix(repaired[: repetition["start"]].strip())
    product = facts.get("product") or "这款产品"
    has_selling_evidence = any(
        _match_selling_point(str(item), repaired)
        for item in (facts.get("selling_points") or [])
    )
    has_product_evidence = product in repaired or has_selling_evidence
    if not repaired or not has_selling_evidence:
        repaired = _fallback_output(facts)
    elif not has_product_evidence:
        repaired = f"今天说说{product}。" + repaired
    elif not re.search(STRUCTURE_PATTERNS["行动指令"], repaired):
        repaired += "\n想要的扣1，赶紧下单！"
    if _bad_claims(repaired, facts) or find_repetition(repaired):
        return _fallback_output(facts)
    return repaired


def feedback_prompt(
    base_prompt: str,
    bad_claims: Iterable[Dict],
    repetition: Dict | None = None,
) -> str:
    claims = list(bad_claims)
    problems: List[str] = []
    if claims:
        details = "；".join(
            f"{claim.get('surface', claim.get('value', ''))}（{claim.get('reason', 'unsupported')}）"
            for claim in claims
        )
        problems.append(f"事实卡中没有依据的表达：{details}")
    if repetition:
        problems.append(
            f"连续重复了“{repetition['phrase']}”约 {repetition['count']} 次"
        )
    details = "；".join(problems)
    return f"""{base_prompt}

【上一版不合格】
上一版出现了：{details}
请重写一版：删除无依据的库存、价格、倒计时、优惠或绝对化表达；不要连续复读同一短语或句式，只使用事实卡中明确提供的信息，并保持短而完整。"""


def generate_guarded(
    generate_raw,
    prompt: str,
    facts: Dict | None = None,
    max_attempts: int = 2,
) -> Tuple[str, Dict]:
    """Generate, validate, optionally retry with feedback, then repair."""
    facts = facts or parse_prompt_facts(prompt)
    guarded_prompt = build_guarded_user_prompt(prompt, facts)
    attempt_prompt = guarded_prompt
    last_output = ""
    last_claims: List[Dict] = []
    last_repetition: Dict | None = None
    repetition_detected = False

    for attempt in range(1, max_attempts + 1):
        last_output = generate_raw(attempt_prompt)
        last_claims = _bad_claims(last_output, facts)
        last_repetition = find_repetition(last_output)
        repetition_detected = repetition_detected or bool(last_repetition)
        if not last_claims and not last_repetition:
            return last_output, {
                "attempts": attempt,
                "repaired": False,
                "bad_claims": [],
                "repetition": None,
                "repetition_detected": repetition_detected,
                "repaired_repetition": False,
            }
        if attempt < max_attempts:
            attempt_prompt = feedback_prompt(guarded_prompt, last_claims, last_repetition)

    repaired = repair_output(last_output, facts)
    return repaired, {
        "attempts": max_attempts,
        "repaired": True,
        "bad_claims": last_claims,
        "repetition": last_repetition,
        "repetition_detected": repetition_detected,
        "repaired_repetition": bool(last_repetition),
    }


__all__ = [
    "GUARD_PROMPT_VERSION",
    "GUARD_SYSTEM_PROMPT",
    "build_fact_card",
    "build_guarded_user_prompt",
    "feedback_prompt",
    "find_repetition",
    "generate_guarded",
    "repair_output",
]
