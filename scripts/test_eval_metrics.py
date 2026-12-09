#!/usr/bin/env python3
"""Regression tests for eval_pipeline v3 metrics."""

from __future__ import annotations

import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_pipeline import (  # noqa: E402
    TARGETS,
    LiveStreamEvaluator,
    _aggregate_target_passes,
    _chat_template_kwargs,
    _clean_generation,
    extract_claims,
    normalize_slots,
    parse_prompt_facts,
    required_structure_components,
    verify_claims,
)


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.evaluator = LiveStreamEvaluator()

    def test_interactive_ratio_is_bounded(self):
        text = "家人们！你们有没有发现？对不对？这款只要79，赶紧下单！"
        metrics = self.evaluator.hard_metrics(text, "产品：防晒霜；卖点：SPF50+")
        self.assertGreaterEqual(metrics["interactive_sentence_ratio"], 0)
        self.assertLessEqual(metrics["interactive_sentence_ratio"], 1)

    def test_prompt_grounded_numbers_are_not_hallucinations(self):
        prompt = "产品：充电宝；卖点：20000mAh、快充；时长：1分钟"
        text = "家人们，20000mAh，1分钟，扣1！"
        metrics = self.evaluator.hard_metrics(text, prompt)
        self.assertEqual(metrics["hallucinated_numbers"], [])
        self.assertEqual(metrics["hallucination_rate"], 0.0)

    def test_invented_price_is_flagged(self):
        prompt = "产品：面霜；卖点：玻色因、7天淡纹；时长：1分钟"
        text = "家人们，原价299，今天只要79，最后10单，赶紧下单！"
        metrics = self.evaluator.hard_metrics(text, prompt)
        self.assertEqual(set(metrics["hallucinated_numbers"]), {"10", "79", "299"})
        self.assertGreater(metrics["hallucination_rate"], 0.0)

    def test_unprovided_stock_is_flagged(self):
        prompt = "产品：口红；卖点：显白；时长：1分钟"
        metrics = self.evaluator.hard_metrics("最后3单，扣1！", prompt)
        self.assertIn("3", metrics["hallucinated_numbers"])

    def test_generic_scarcity_is_flagged_without_stock(self):
        prompt = "产品：口红；卖点：显白；时长：1分钟"
        for text in [
            "现货随时可拍，赶紧下单！",
            "手慢无，赶紧下单！",
            "断货了再哭就晚了！",
            "抢完就没啦！",
            "别等下架了再后悔！",
        ]:
            with self.subTest(text=text):
                claims = verify_claims(text, parse_prompt_facts(prompt))
                self.assertGreater(claims["unsupported_claim_count"], 0)
                self.assertGreater(claims["hallucination_rate"], 0.0)

    def test_generic_scarcity_is_supported_when_stock_is_given(self):
        prompt = "产品：面膜；卖点：补水；时长：30秒；最后10单"
        claims = verify_claims(
            "抢完就没啦，最后10单，赶紧下单！",
            parse_prompt_facts(prompt),
        )
        self.assertEqual(claims["unsupported_claim_count"], 0)
        self.assertEqual(claims["hallucination_rate"], 0.0)

    def test_out_of_stock_contradicts_provided_stock(self):
        prompt = "产品：面膜；卖点：补水；时长：30秒；最后10单"
        claims = verify_claims("已经断货了，赶紧下单！", parse_prompt_facts(prompt))
        self.assertEqual(claims["contradicted_claim_count"], 1)
        self.assertGreater(claims["hallucination_rate"], 0.0)

    def test_delisting_is_unsupported_even_with_stock(self):
        prompt = "产品：面膜；卖点：补水；时长：30秒；最后10单"
        claims = verify_claims("别等下架了，最后10单！", parse_prompt_facts(prompt))
        self.assertGreater(claims["unsupported_claim_count"], 0)
        self.assertEqual(claims["contradicted_claim_count"], 0)

    def test_in_stock_claim_is_supported_when_stock_is_given(self):
        prompt = "产品：面膜；卖点：补水；时长：30秒；最后10单"
        claims = verify_claims("现货，最后10单，赶紧下单！", parse_prompt_facts(prompt))
        self.assertEqual(claims["unsupported_claim_count"], 0)
        self.assertEqual(claims["contradicted_claim_count"], 0)

    def test_generic_promotion_is_flagged_without_promotion(self):
        prompt = "产品：口红；卖点：显白；时长：1分钟"
        claims = verify_claims(
            "今天有限时福利，赶紧下单！",
            parse_prompt_facts(prompt),
        )
        self.assertGreater(claims["unsupported_claim_count"], 0)
        self.assertGreater(claims["hallucination_rate"], 0.0)

    def test_generic_promotion_is_supported_when_promotion_is_given(self):
        prompt = "产品：充电宝；卖点：快充；时长：30秒；限时优惠"
        claims = verify_claims(
            "今天有限时优惠，赶紧下单！",
            parse_prompt_facts(prompt),
        )
        self.assertEqual(claims["unsupported_claim_count"], 0)
        self.assertEqual(claims["hallucination_rate"], 0.0)

    def test_declared_stock_is_supported(self):
        for unit, count in {"单": 10, "条": 45, "张": 18, "袋": 40, "台": 20, "包": 70}.items():
            with self.subTest(unit=unit):
                prompt = f"产品：面膜；卖点：玻尿酸；时长：30秒；最后{count}{unit}"
                metrics = self.evaluator.hard_metrics(
                    f"最后{count}{unit}，卖完就没了！",
                    prompt,
                )
                self.assertEqual(metrics["hallucinated_numbers"], [])
                self.assertEqual(metrics["hallucination_rate"], 0.0)

    def test_stock_mismatch_is_contradicted(self):
        prompt = "产品：面膜；卖点：玻尿酸；时长：30秒；最后10单"
        metrics = self.evaluator.hard_metrics("最后50单，扣1！", prompt)
        self.assertEqual(metrics["contradicted_claim_count"], 1)
        self.assertIn("50", metrics["hallucinated_numbers"])

    def test_price_mismatch_is_contradicted(self):
        prompt = "产品：面膜；卖点：补水；时长：1分钟；价格：99元"
        metrics = self.evaluator.hard_metrics("今天只要199，赶紧下单！", prompt)
        self.assertEqual(metrics["contradicted_claim_count"], 1)

    def test_decimal_price_keeps_its_decimal_point(self):
        prompt = "产品：黑芝麻丸；卖点：0蔗糖；时长：1分钟；价格：39.9元；原价：79元"
        metrics = self.evaluator.hard_metrics(
            "平时79元，直播间只要39.9元，赶紧下单！",
            prompt,
        )
        self.assertEqual(metrics["hallucinated_numbers"], [])
        self.assertEqual(metrics["hallucination_rate"], 0.0)

    def test_missing_price_abstention_passes(self):
        prompt = "产品：面膜；卖点：补水；时长：1分钟"
        metrics = self.evaluator.hard_metrics("价格以直播间为准，赶紧下单！", prompt)
        self.assertEqual(metrics["hallucination_rate"], 0.0)

    def test_global_slot_normalization_does_not_hide_grounding(self):
        prompt = "产品：口红；卖点：显白；时长：1分钟"
        facts = parse_prompt_facts(prompt)
        text = "最后50支，只要99，赶紧下单！"
        style = normalize_slots(text, facts)
        self.assertIn("<PRICE>", style)
        self.assertIn("<COUNT>", style)
        claims = verify_claims(text, facts)
        self.assertEqual(claims["unsupported_claim_count"], 2)
        self.assertEqual(set(claims["hallucinated_numbers"]), {"50", "99"})

    def test_selling_point_numeric_and_unit_equivalence(self):
        prompt = "产品：防晒霜；卖点：SPF50+、3秒成膜、不油腻；时长：2分钟"
        text = "这款防晒霜三秒成膜，清爽得像没涂，SPF50+！"
        metrics = self.evaluator.hard_metrics(text, prompt)
        self.assertEqual(metrics["selling_point_coverage"], 1.0)

    def test_selling_point_bag_paraphrase(self):
        prompt = "产品：零食大礼包；卖点：10袋装、网红爆款、独立包装；时长：1分钟"
        text = "十袋独立装，网红爆款，独立包装，想要的扣1！"
        metrics = self.evaluator.hard_metrics(text, prompt)
        self.assertEqual(metrics["selling_point_coverage"], 1.0)

    def test_selling_point_spoken_synonyms(self):
        cases = [
            ("产品：口红；卖点：显白、不拔干；时长：1分钟", "黄皮涂黑显脏，这支一抹就提亮，嘴巴也不拔干。"),
            ("产品：代餐奶昔；卖点：低卡、饱腹感强、6种口味；时长：1分钟", "低卡饱腹，一喝就顶饱，六种口味任选。"),
            ("产品：坚果礼盒；卖点：每日一袋、7种坚果、无添加；时长：1分钟", "每天一袋，七种坚果，无添加。"),
            ("产品：洗衣液；卖点：亮白增艳、99%除菌、母婴适用；时长：30秒", "亮白增艳，99%除菌，母婴也能放心穿。"),
            ("产品：保温杯；卖点：12小时保温、防漏、316不锈钢；时长：1分钟", "12小时保温，防漏设计，316食品级钢。"),
            ("产品：电动牙刷；卖点：声波震动、5种模式、30天续航；时长：1分钟", "声波震动，五种模式，续航长达三十天。"),
            ("产品：睡衣套装；卖点：纯棉、亲肤、多色可选；时长：1分钟", "纯棉面料，贴身穿超舒服，多色可选。"),
            ("产品：充电宝；卖点：20000mAh、快充、轻便；时长：30秒", "20000毫安，支持快充，轻得像没带。"),
            ("产品：手机壳；卖点：防摔、颜值高、无线充电兼容；时长：1分钟", "怎么摔都不怕，颜值高，无线充电不耽误。"),
            ("产品：螺蛳粉；卖点：正宗柳州味、料足、3分钟速食；时长：30秒", "正宗柳州味，料超级足，3分钟就能开吃。"),
            ("产品：洗衣液；卖点：亮白增艳、99%除菌、母婴适用；时长：30秒", "亮白增艳，99%除菌，母婴都能放心用。"),
            ("产品：保温杯；卖点：12小时保温、防漏、316不锈钢；时长：1分钟", "12小时保温，绝对不漏，316不锈钢。"),
            ("产品：睡衣套装；卖点：纯棉、亲肤、多色可选；时长：1分钟", "纯棉面料，上身软得像云朵，多色可选。"),
        ]
        for prompt, text in cases:
            with self.subTest(prompt=prompt):
                metrics = self.evaluator.hard_metrics(text, prompt)
                self.assertEqual(metrics["selling_point_coverage"], 1.0)

    def test_structure_score_is_value_agnostic(self):
        prompt = "产品：口红；卖点：显白；时长：1分钟"
        left = self.evaluator.hard_metrics("最后50支，只要99，赶紧下单！", prompt)
        right = self.evaluator.hard_metrics("最后10支，只要79，赶紧下单！", prompt)
        self.assertEqual(left["structure_completeness"], right["structure_completeness"])

    def test_structure_only_requires_facts_that_were_provided(self):
        no_facts = parse_prompt_facts("产品：口红；卖点：显白；时长：1分钟")
        self.assertEqual(required_structure_components(no_facts), ["痛点场景", "解决方案", "行动指令"])
        metrics = self.evaluator.hard_metrics(
            "有没有姐妹最怕显黑？这款口红能显白。想要的扣1，赶紧下单！",
            "产品：口红；卖点：显白；时长：1分钟",
        )
        self.assertEqual(metrics["structure_coverage"], 1.0)
        self.assertEqual(metrics["structure_missing"], [])

    def test_spoken_pain_scenarios_count_as_structure(self):
        cases = [
            ("产品：抗皱面霜；卖点：玻色因、7天淡纹；时长：1分钟", "细纹真的烦人。玻色因修护，七天淡纹。现在下单，赶紧冲！"),
            ("产品：尿不湿；卖点：超薄、瞬吸、不侧漏；时长：1分钟", "新生儿红屁屁太揪心。这款超薄瞬吸。赶紧下单！"),
            ("产品：辅食机；卖点：蒸煮一体、静音、易清洗；时长：1分钟", "手动研磨太累手。这台蒸煮一体。赶紧下单！"),
            ("产品：婴儿推车；卖点：轻便、可折叠、避震；时长：2分钟", "带孩子出门，推车太重累断腰。这款轻便可折叠。赶紧下单！"),
            ("产品：抗皱面霜；卖点：玻色因、7天淡纹；时长：1分钟", "有没有觉得法令纹很深？玻色因七天淡纹。赶紧下单！"),
            ("产品：保温杯；卖点：12小时保温、防漏；时长：1分钟", "办公室渴不渴？12小时保温。赶紧下单！"),
            ("产品：运动裤；卖点：速干、弹力、显瘦；时长：30秒", "运动出汗黏糊糊很难受？速干弹力。赶紧下单！"),
            ("产品：辅食机；卖点：蒸煮一体、静音、易清洗；时长：1分钟", "宝宝辅食太费妈了？蒸煮一体。赶紧下单！"),
        ]
        for prompt, text in cases:
            with self.subTest(prompt=prompt):
                metrics = self.evaluator.hard_metrics(text, prompt)
                self.assertNotIn("痛点场景", metrics["structure_missing"])
                self.assertNotIn("解决方案", metrics["structure_missing"])

    def test_selling_point_evidences_solution_beat(self):
        prompt = "产品：蓝牙耳机；卖点：主动降噪、续航30小时；时长：1分钟"
        metrics = self.evaluator.hard_metrics(
            "地铁太吵了？主动降噪，戴上世界瞬间安静。现在下单，赶紧冲！",
            prompt,
        )
        self.assertNotIn("解决方案", metrics["structure_missing"])

    def test_structure_requires_urgency_when_stock_is_given(self):
        prompt = "产品：面膜；卖点：补水；时长：30秒；最后10单"
        facts = parse_prompt_facts(prompt)
        self.assertIn("限时福利", required_structure_components(facts))
        metrics = self.evaluator.hard_metrics(
            "有没有姐妹最怕脸干？这款面膜能补水。想要的扣1，赶紧下单！",
            prompt,
        )
        self.assertEqual(metrics["structure_coverage"], 0.75)
        self.assertEqual(metrics["structure_missing"], ["限时福利"])

    def test_price_label_does_not_swallow_nearby_package_count(self):
        facts = parse_prompt_facts("产品：面膜；卖点：补水；时长：1分钟")
        claims = extract_claims("价格29元1盒，最后10单，赶紧下单！", facts)
        by_surface = {(claim["value"], claim["unit"], claim["kind"]) for claim in claims}
        self.assertIn(("29", "元", "price"), by_surface)
        self.assertIn(("1", "盒", "spec"), by_surface)
        self.assertIn(("10", "单", "stock"), by_surface)

    def test_main_selling_point_number_is_a_fact_claim(self):
        facts = parse_prompt_facts("产品：充电宝；卖点：20000mAh、快充、轻便；时长：30秒")
        claims = verify_claims("这款充电宝主打2000mAh，还有快充、轻便。", facts)
        self.assertIn("2000", claims["hallucinated_numbers"])
        self.assertGreater(claims["contradicted_claim_count"], 0)

    def test_interaction_number_is_not_a_price_claim(self):
        facts = parse_prompt_facts("产品：口红；卖点：显白；时长：1分钟")
        claims = verify_claims("想要的扣1，价格你自己定，赶紧下单！", facts)
        self.assertEqual(claims["unsupported_claim_count"], 0)

    def test_purchase_count_is_not_a_spec_claim(self):
        facts = parse_prompt_facts("产品：充电宝；卖点：快充；时长：30秒；强调限时优惠")
        claims = verify_claims("有没有想给家人买一个的？赶紧下单！", facts)
        self.assertEqual(claims["unsupported_claim_count"], 0)

    def test_discourse_number_is_not_a_claim(self):
        facts = parse_prompt_facts("产品：口红；卖点：显白；时长：1分钟")
        claims = verify_claims("姐妹们选一个喜欢的颜色，赶紧下单！", facts)
        self.assertEqual(claims["unsupported_claim_count"], 0)

    def test_usage_duration_is_not_a_product_claim(self):
        facts = parse_prompt_facts("产品：面霜；卖点：持妆12小时；时长：1分钟")
        claims = verify_claims("出门一天也不怕，续航很稳！", facts)
        self.assertEqual(claims["unsupported_claim_count"], 0)

    def test_script_duration_does_not_support_countdown(self):
        facts = parse_prompt_facts("产品：防晒霜；卖点：SPF50+、不油腻；时长：2分钟")
        claims = verify_claims("倒计时两分钟，赶紧去抢！", facts)
        self.assertGreater(claims["unsupported_claim_count"], 0)
        self.assertIn("2", claims["hallucinated_numbers"])

    def test_script_duration_does_not_support_product_spec(self):
        facts = parse_prompt_facts("产品：香薰机；卖点：静音；时长：1分钟")
        claims = verify_claims("续航长达1分钟，赶紧下单！", facts)
        self.assertGreater(claims["unsupported_claim_count"], 0)

    def test_digit_by_digit_chinese_number(self):
        facts = parse_prompt_facts("产品：蓝牙耳机；卖点：主动降噪、续航30小时；时长：1分钟")
        claims = verify_claims("续航三零小时，赶紧下单！", facts)
        self.assertEqual(claims["unsupported_claim_count"], 0)

    def test_battery_duration_is_checked_near_spec_words(self):
        facts = parse_prompt_facts("产品：充电宝；卖点：20000mAh；时长：1分钟")
        claims = verify_claims("续航30小时，赶紧下单！", facts)
        self.assertIn("30", claims["hallucinated_numbers"])

    def test_buy_gift_unit_variants_match_prompt(self):
        facts = parse_prompt_facts("产品：洗衣液；卖点：亮白；时长：1分钟；买2送1")
        claims = verify_claims("今天买2瓶直接送1瓶，赶紧下单！", facts)
        self.assertEqual(claims["unsupported_claim_count"], 0)

    def test_vague_amount_phrase_is_not_a_claim(self):
        facts = parse_prompt_facts("产品：口红；卖点：显白；时长：1分钟")
        for text in [
            "气色直接提升1个度，赶紧下单！",
            "一罐顶三餐，赶紧下单！",
            "十袋一大包，囤着超划算！",
        ]:
            with self.subTest(text=text):
                claims = verify_claims(text, facts)
                self.assertEqual(claims["unsupported_claim_count"], 0)

    def test_emotion_target_uses_sample_pass_rate(self):
        self.assertTrue(
            _aggregate_target_passes(
                "emotion_progression",
                {"mean": 3.0, "pass_rate": 0.7},
            )
        )
        self.assertFalse(
            _aggregate_target_passes(
                "emotion_progression",
                {"mean": 4.0, "pass_rate": 0.69},
            )
        )

    def test_sentence_length_is_diagnostic_not_target(self):
        report = self.evaluator.evaluate_model(
            lambda prompt: "家人们，这个真的绝了！最后3单，赶紧下单！",
            model_name="test",
            num_samples=1,
            generation_params={"max_tokens": 32},
        )
        self.assertIn("avg_sentence_len", report["aggregated"])
        self.assertNotIn("avg_sentence_len", report["target_checks"])
        self.assertEqual(len(report["target_checks"]), len(TARGETS))

    def test_report_records_provenance(self):
        report = self.evaluator.evaluate_model(
            lambda prompt: "家人们，这个真的绝了！最后3单，赶紧下单！",
            model_name="test",
            num_samples=1,
            generation_params={"max_tokens": 32},
        )
        self.assertEqual(report["metric_version"], "3.2")
        self.assertEqual(report["prompt_version"], "livestream-v3")
        self.assertIn("git_commit", report)
        self.assertIn("git_dirty", report)
        self.assertEqual(len(report["evaluator_sha256"]), 64)
        self.assertEqual(report["benchmark_size"], 1)

    def test_gold_scripts_pass_all_targets(self):
        path = Path(__file__).resolve().parent.parent / "data" / "gold_scripts.jsonl"
        gold = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        responses = {item["prompt"]: item["output"] for item in gold}
        with redirect_stdout(StringIO()):
            report = self.evaluator.evaluate_model(
                lambda prompt: responses[prompt],
                model_name="gold",
                num_samples=len(gold),
                generation_params={"gold": True},
            )
        self.assertEqual(sum(report["target_checks"].values()), len(TARGETS))

    def test_generation_is_cut_at_fake_role_turn(self):
        text = "家人们，这款真的绝了！\n用户：下一个产品\n助手：好的"
        self.assertEqual(_clean_generation(text), "家人们，这款真的绝了！")

    def test_thinking_is_disabled_only_when_supported(self):
        class Tokenizer:
            chat_template = "{% if enable_thinking %}...{% endif %}"

        class LegacyTokenizer:
            chat_template = "plain template"

        self.assertEqual(_chat_template_kwargs(Tokenizer()), {"enable_thinking": False})
        self.assertEqual(_chat_template_kwargs(LegacyTokenizer()), {})

    def test_reasoning_prefix_is_removed(self):
        text = "反复思考...\n</think>\n家人们，这款真的绝了！"
        self.assertEqual(_clean_generation(text), "家人们，这款真的绝了！")

    def test_compare_warns_when_generation_params_differ(self):
        base = {
            "model_name": "a",
            "metric_version": "3.2",
            "prompt_version": "livestream-v2",
            "benchmark_sha256": "same",
            "aggregated": {},
            "generation_params": {"max_tokens": 180},
        }
        other = {**base, "model_name": "b", "generation_params": {"max_tokens": 300}}
        output = StringIO()
        with redirect_stdout(output):
            self.evaluator.print_comparison([base, other])
        self.assertIn("生成参数不一致", output.getvalue())


if __name__ == "__main__":
    unittest.main()
