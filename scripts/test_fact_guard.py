#!/usr/bin/env python3
"""Regression tests for the fact-card and post-generation guardrails."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fact_guard import (  # noqa: E402
    GUARD_SYSTEM_PROMPT,
    build_fact_card,
    build_guarded_user_prompt,
    feedback_prompt,
    find_repetition,
    generate_guarded,
    repair_output,
)
from eval_pipeline import TARGETS, LiveStreamEvaluator, _target_passes, parse_prompt_facts  # noqa: E402


class FactGuardTests(unittest.TestCase):
    def test_fact_card_marks_missing_fields(self):
        prompt = "产品：口红；卖点：显白、不拔干；时长：1分钟"
        card = build_fact_card(prompt)
        self.assertIn("产品：口红", card)
        self.assertIn("卖点：显白、不拔干", card)
        self.assertIn("价格：未提供", card)
        self.assertIn("库存：未提供", card)
        self.assertIn("优惠：未提供", card)
        self.assertIn("仅口播长度，不是倒计时", card)

    def test_fact_card_shows_provided_stock(self):
        prompt = "产品：面膜；卖点：补水；时长：30秒；最后10单"
        card = build_fact_card(prompt)
        self.assertIn("库存：10单", card)
        self.assertIn("优惠：最后10单", card)

    def test_guarded_prompt_contains_hard_checks(self):
        prompt = "产品：口红；卖点：显白；时长：1分钟"
        guarded = build_guarded_user_prompt(prompt)
        self.assertIn("库存“未提供”时", guarded)
        self.assertIn("优惠“未提供”时", guarded)
        self.assertIn("口播时长不是倒计时", guarded)
        self.assertIn("只允许使用事实卡中的卖点", GUARD_SYSTEM_PROMPT)

    def test_repair_removes_unprovided_stock(self):
        prompt = "产品：口红；卖点：显白；时长：1分钟"
        facts = parse_prompt_facts(prompt)
        repaired = repair_output("库存不多，现货随时可拍，手慢无！赶紧下单！", facts)
        self.assertNotIn("库存不多", repaired)
        self.assertNotIn("现货", repaired)
        self.assertNotIn("手慢无", repaired)
        self.assertIn("下单", repaired)

    def test_repair_keeps_supported_stock(self):
        prompt = "产品：面膜；卖点：补水；时长：30秒；最后10单"
        facts = parse_prompt_facts(prompt)
        repaired = repair_output("最后10单，赶紧下单！", facts)
        self.assertIn("最后10单", repaired)

    def test_repair_removes_absolute_claim(self):
        prompt = "产品：尿不湿；卖点：超薄；时长：1分钟"
        facts = parse_prompt_facts(prompt)
        repaired = repair_output("品质绝对放心！赶紧下单！", facts)
        self.assertNotIn("绝对", repaired)
        self.assertIn("下单", repaired)

    def test_find_repetition_detects_degeneration(self):
        text = "这款充电宝主打快充。有没有姐妹们最怕" + "宝妈们最怕" * 30 + "赶紧下单！"
        repetition = find_repetition(text)
        self.assertIsNotNone(repetition)
        self.assertIn("宝妈", repetition["phrase"])
        self.assertGreaterEqual(repetition["count"], 3)
        self.assertGreaterEqual(repetition["span"], 40)

    def test_find_repetition_uses_longest_run_after_short_variant(self):
        text = (
            "有没有姐妹，早上最容易被忽略的，就是"
            + "早上最容易被忽略的，就是" * 4
            + "早上最最容易忽略的，就是"
            + "早上最容易被忽略的，就是" * 20
        )
        repetition = find_repetition(text)
        self.assertIsNotNone(repetition)
        self.assertGreater(repetition["span"], 200)
        self.assertGreaterEqual(repetition["count"], 20)

    def test_find_repetition_ignores_natural_repeated_address(self):
        text = (
            "家人们看过来，这款面膜主打补水。姐妹们，敷完很舒服。"
            "家人们，价格以直播间为准。喜欢的姐妹赶紧下单，听懂的扣1。"
        )
        self.assertIsNone(find_repetition(text))

    def test_repair_truncates_repetition_and_keeps_call_to_action(self):
        prompt = "产品：口红；卖点：显白、不拔干；时长：1分钟"
        facts = parse_prompt_facts(prompt)
        text = "这款口红主打显白、不拔干。有没有姐妹们最怕" + "宝妈们最怕" * 30 + "赶紧下单！"
        repaired = repair_output(text, facts)
        self.assertIsNone(find_repetition(repaired))
        self.assertIn("口红", repaired)
        self.assertIn("显白", repaired)
        self.assertIn("下单", repaired)
        self.assertLess(len(repaired), 160)

    def test_repair_drops_unfinished_fragment_when_prefix_has_no_selling_point(self):
        prompt = "产品：内衣；卖点：无钢圈、聚拢、透气；时长：1分钟"
        facts = parse_prompt_facts(prompt)
        text = "今天简单聊聊内衣。有没有姐妹们最怕" + "宝妈们最怕" * 30
        repaired = repair_output(text, facts)
        self.assertIsNone(find_repetition(repaired))
        self.assertNotIn("有没有姐妹", repaired)
        self.assertIn("内衣", repaired)
        self.assertIn("无钢圈", repaired)
        self.assertIn("聚拢", repaired)
        self.assertIn("透气", repaired)
        self.assertIn("下单", repaired)

    def test_repair_handles_single_sentence_prefix_loop(self):
        prompt = "产品：电动牙刷；卖点：声波震动、5种模式、30天续航；时长：1分钟；对比手动牙刷"
        facts = parse_prompt_facts(prompt)
        text = (
            "有没有姐妹，早上最容易被忽略的，就是"
            + "早上最容易被忽略的，就是" * 4
            + "早上最最容易忽略的，就是"
            + "早上最容易被忽略的，就是" * 20
        )
        repaired = repair_output(text, facts)
        self.assertIsNone(find_repetition(repaired))
        self.assertLess(len(repaired), 160)
        self.assertIn("电动牙刷", repaired)
        self.assertIn("声波震动", repaired)
        self.assertIn("5种模式", repaired)
        self.assertIn("30天续航", repaired)
        self.assertIn("下单", repaired)

    def test_fallback_keeps_provided_price_and_stock(self):
        prompt = "产品：面膜；卖点：补水；价格：59元；原价：99元；最后10单"
        facts = parse_prompt_facts(prompt)
        repaired = repair_output("有没有姐妹最怕" + "宝妈们最怕" * 30, facts)
        self.assertIn("59元", repaired)
        self.assertIn("99元", repaired)
        self.assertIn("最后10单", repaired)

    def test_fallback_passes_spoken_and_other_targets(self):
        prompt = "产品：坚果礼盒；卖点：每日一袋、7种坚果、无添加；时长：1分钟"
        facts = parse_prompt_facts(prompt)
        repaired = repair_output("有没有姐妹最怕" + "宝妈们最怕" * 30, facts)
        metrics = LiveStreamEvaluator().evaluate_single(repaired, prompt, facts=facts)
        failed = [key for key in TARGETS if not _target_passes(key, metrics[key])]
        self.assertFalse(failed, f"fallback failed targets: {failed}")
        self.assertGreaterEqual(metrics["spoken_ratio"], 0.02)

    def test_generate_guarded_retries_then_accepts_safe_output(self):
        prompt = "产品：口红；卖点：显白、不拔干；时长：1分钟"
        outputs = iter([
            "库存不多，手慢无！赶紧下单！",
            "这支口红显白、不拔干，想要的扣1，赶紧下单！",
        ])
        text, meta = generate_guarded(lambda _: next(outputs), prompt)
        self.assertNotIn("库存不多", text)
        self.assertEqual(meta["attempts"], 2)
        self.assertFalse(meta["repaired"])

    def test_generate_guarded_retries_after_repetition(self):
        prompt = "产品：口红；卖点：显白、不拔干；时长：1分钟"
        outputs = iter([
            "这款口红显白、不拔干。有没有姐妹们最怕" + "宝妈们最怕" * 30 + "赶紧下单！",
            "这支口红显白、不拔干，想要的扣1，赶紧下单！",
        ])
        text, meta = generate_guarded(lambda _: next(outputs), prompt)
        self.assertEqual(meta["attempts"], 2)
        self.assertFalse(meta["repaired"])
        self.assertTrue(meta["repetition_detected"])
        self.assertFalse(meta["repaired_repetition"])
        self.assertIsNone(find_repetition(text))

    def test_generate_guarded_repairs_persistent_repetition(self):
        prompt = "产品：口红；卖点：显白、不拔干；时长：1分钟"
        repetitive = "这款口红主打显白、不拔干。有没有姐妹们最怕" + "宝妈们最怕" * 30 + "赶紧下单！"
        text, meta = generate_guarded(lambda _: repetitive, prompt, max_attempts=2)
        self.assertTrue(meta["repaired"])
        self.assertTrue(meta["repetition_detected"])
        self.assertTrue(meta["repaired_repetition"])
        self.assertIn("宝妈", meta["repetition"]["phrase"])
        self.assertIsNone(find_repetition(text))
        self.assertIn("口红", text)
        self.assertIn("下单", text)

    def test_feedback_prompt_reports_repetition(self):
        repetition = find_repetition("有没有姐妹们最怕" + "宝妈们最怕" * 30)
        self.assertIsNotNone(repetition)
        prompt = feedback_prompt("原始要求", [], repetition)
        self.assertIn(repetition["phrase"], prompt)
        self.assertIn(str(repetition["count"]), prompt)
        self.assertIn("不要连续复读", prompt)

    def test_generate_guarded_repairs_after_repeated_failure(self):
        prompt = "产品：口红；卖点：显白；时长：1分钟"
        text, meta = generate_guarded(
            lambda _: "库存不多，手慢无！赶紧下单！",
            prompt,
            max_attempts=2,
        )
        self.assertNotIn("库存不多", text)
        self.assertTrue(meta["repaired"])
        self.assertIn("下单", text)


    def test_guard_rejects_duration_mismatch_and_retries(self):
        prompt = "产品：电动牙刷；卖点：声波震动；时长：1分钟"
        outputs = iter([
            "三十秒讲电动牙刷，声波震动。想要的扣1！",
            "今天讲电动牙刷，声波震动。想要的扣1！",
        ])
        text, meta = generate_guarded(lambda _: next(outputs), prompt, max_attempts=2)
        self.assertEqual(meta["attempts"], 2)
        self.assertNotIn("三十秒", text)
        self.assertFalse(meta["repaired"])

    def test_guard_does_not_flag_duration_inside_selling_point(self):
        prompt = "产品：速食汤；卖点：30秒速食；时长：1分钟"
        text, meta = generate_guarded(
            lambda _: "速食汤30秒速食，想要的扣1！",
            prompt,
            max_attempts=1,
        )
        self.assertEqual(meta["attempts"], 1)
        self.assertEqual(meta["global_violations"], [])
        self.assertIn("30秒速食", text)

    def test_guard_requires_provided_stock(self):
        prompt = "产品：面膜；卖点：补水；时长：30秒；最后10单"
        text, meta = generate_guarded(
            lambda _: "今天面膜补水，想要的扣1！",
            prompt,
            max_attempts=2,
        )
        self.assertIn("最后10单", text)
        self.assertTrue(meta["repaired"])
        self.assertTrue(meta["global_violations"])

    def test_repair_removes_duplicate_long_sentences(self):
        prompt = "产品：智能门锁；卖点：指纹解锁、密码开锁、防撬报警；时长：30秒"
        facts = parse_prompt_facts(prompt)
        text = (
            "今天聊聊智能门锁。这款智能门锁主打指纹解锁。"
            "还有密码开锁、防撬报警，用着很省心。出门怎么判断？"
            "这款智能门锁主打指纹解锁。还有密码开锁、防撬报警，用着很省心。"
            "想要的扣1！"
        )
        repaired = repair_output(text, facts)
        self.assertEqual(repaired.count("这款智能门锁主打指纹解锁"), 1)
        self.assertEqual(repaired.count("还有密码开锁、防撬报警，用着很省心"), 1)
        self.assertIn("想要的扣1", repaired)

    def test_guard_repairs_duplicate_sentences_without_retry(self):
        prompt = "产品：智能门锁；卖点：指纹解锁、密码开锁、防撬报警；时长：30秒"
        calls = 0

        def generate(_):
            nonlocal calls
            calls += 1
            return (
                "今天聊聊智能门锁。这款智能门锁主打指纹解锁。"
                "还有密码开锁、防撬报警，用着很省心。出门怎么判断？"
                "这款智能门锁主打指纹解锁。还有密码开锁、防撬报警，用着很省心。"
                "想要的扣1！"
            )

        text, meta = generate_guarded(generate, prompt, max_attempts=2)
        self.assertEqual(calls, 1)
        self.assertEqual(meta["attempts"], 1)
        self.assertTrue(meta["repaired"])
        self.assertTrue(any(
            item["reason"] == "duplicate_sentence"
            for item in meta["global_violations"]
        ))
        self.assertEqual(text.count("这款智能门锁主打指纹解锁"), 1)

    def test_guard_rejects_truncated_selling_point_number(self):
        prompt = "产品：充电宝；卖点：20000mAh、快充、轻便；时长：30秒"
        outputs = iter([
            "这款充电宝主打2000mAh，还有快充、轻便。想要的扣1！",
            "这款充电宝主打20000mAh，还有快充、轻便。想要的扣1！",
        ])
        text, meta = generate_guarded(lambda _: next(outputs), prompt, max_attempts=2)
        self.assertEqual(meta["attempts"], 2)
        self.assertNotIn("2000mAh", text)
        self.assertIn("20000mAh", text)

    def test_guard_rejects_price_spec_slot_confusion(self):
        prompt = "产品：电动牙刷；卖点：30天续航；时长：1分钟"
        outputs = iter([
            "到手30天续航，想要的扣1！",
            "电动牙刷30天续航，想要的扣1！",
        ])
        text, meta = generate_guarded(lambda _: next(outputs), prompt, max_attempts=2)
        self.assertEqual(meta["attempts"], 2)
        self.assertNotIn("到手30天续航", text)
        self.assertIn("30天续航", text)

    def test_guard_rejects_promotion_when_none_provided(self):
        prompt = "产品：垃圾袋；卖点：加厚材质；时长：30秒"
        outputs = iter([
            "直播间活动每天都有，加厚材质，想要的扣1！",
            "垃圾袋加厚材质，想要的扣1！",
        ])
        text, meta = generate_guarded(lambda _: next(outputs), prompt, max_attempts=2)
        self.assertEqual(meta["attempts"], 2)
        self.assertNotIn("活动", text)

    def test_guard_accepts_clean_output_without_retry(self):
        prompt = "产品：垃圾袋；卖点：加厚材质；时长：30秒"
        text, meta = generate_guarded(
            lambda _: "垃圾袋加厚材质，想要的扣1！",
            prompt,
            max_attempts=2,
        )
        self.assertEqual(meta["attempts"], 1)
        self.assertEqual(meta["global_violations"], [])
        self.assertFalse(meta["repaired"])


if __name__ == "__main__":
    unittest.main()
