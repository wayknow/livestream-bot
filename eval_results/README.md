# Evaluation reports

## 当前结论（2026-11-30，v3.2）

权威结果：[`V32_RESULTS.md`](V32_RESULTS.md)。未见产品与 SFT-v5：[`UNSEEN_RESULTS.md`](UNSEEN_RESULTS.md)。协议：[`V3_PROTOCOL.md`](V3_PROTOCOL.md)。

| 模型 | 目标 | 结构 | 幻觉 | 说明 |
|---|---:|---:|---:|---|
| Qwen3.5-4B base | 7/8 | 0.845 | 0.729 | 会编库存/促销 |
| Qwen3.5-4B SFT-v4 s0 | 8/8 | 0.987 | 0.044 | 模板化仍重 |
| Qwen3.5-4B SFT-v4 s1 | 8/8 | 0.976 | 0.033 | 模板化仍重 |
| Qwen3.5-9B base | 7/8 | 1.000 | 0.696 | 事实约束失败 |
| **SFT-v4 + guard-r1 / 未见集** | 8/8 | 0.954 | 0.000 | 单条 37/40；有产品贴合错误 |
| SFT-v5 + guard-r1 / 未见集 | 8/8 | 0.970 | 0.000 | 单条 29/40；暂不替换 |

v3.2 修正了 v3.1 的 claim 漏检：`现货`、`手慢无`、`断货`、`抢完`、`限时福利` 等泛化表达现在也按事实轨校验；库存已给明确数量时，`断货/售罄/没货/缺货` 计为 contradiction。

## 当前报告

- `eval_v32_rescore_qwen3.5-4b-base-v32_20261130_180214.json`
- `eval_v32_rescore_qwen3.5-4b-sft-v32_20261130_180214.json`
- `eval_v32_rescore_qwen3.5-4b-sft-v32-s1_20261130_180214.json`
- `eval_v32_rescore_qwen3.5-9b-base-v32_20261130_180214.json`
- `eval_v3_qwen3.5-4b-base-v32-s0-guard_20261130_174521.json`
- `eval_v3_qwen3.5-4b-sft-v32-s0-guard_20261130_175330.json`
- `eval_v3_qwen3.5-9b-base-v32-guard-s0_20261130_182905.json`
- `eval_v3_qwen3.5-4b-sft-v32-r1-guard-s0_20261130_184319.json`
- `eval_v3_qwen3.5-4b-sft-v4-unseen-v1-s0_20261130_185802.json`
- `eval_v3_qwen3.5-4b-sft-v5-v32-r1-guard-s0_20261130_201622.json`
- `eval_v3_qwen3.5-4b-sft-v5-unseen-v1-s0_20261130_202734.json`

只比较 `metric_version`、`prompt_version`、`benchmark_sha256` 和 `generation_params` 都相同的报告。`livestream-v3`、`livestream-v3.2-guard` 与 `livestream-v3.2-guard-r1` 不能混比。

## 历史结果

- v3.1 / SFT-v4：`V3_SFT_V4_RESULTS.md`。其 0.011/0.000 幻觉是 v3.1 漏检，已被 v3.2 的 0.044/0.033 取代。
- v3 离线重算：`V3_RESCORE.md`。
- v2：`V2_RESULTS.md`。有句长目标和数字型幻觉检测问题，仅保留作历史。
- v1：2026-11-24 之前的报告无效，KTO 数字由多次运行拼接，不能用于结论。

## 复现

```bash
python scripts/test_eval_metrics.py
python scripts/test_fact_guard.py
python scripts/rescore_v32.py

PYTHON=/Users/xiaoxiao/miniconda3/envs/mlx/bin/python \
  SEED=0 SAMPLES=30 MAX_TOKENS=300 STRICT_FACTS=1 \
  bash scripts/eval_qwen35_pair.sh
```
