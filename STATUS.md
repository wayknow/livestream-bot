# 直播话术助手 — 开发状态

**最后更新**：2026-12-09<br>
**当前结论**：Qwen3.5-4B + SFT-v4 + guard-r1.2.1 仍是当前方案：seed 0 旧 benchmark 单条 30/30、未见集 40/40；seed 1/2 旧集 29/30、未见集 38/40。三组 seed 的时长串档、库存漏报、价格槽位混淆、无优惠促销四类事实问题均为 0。剩余问题集中在互动/口语下限和模板感；20 条主线粗看包已生成。

---

## 一句话状态

> 偏好优化线已于 2026-12-09 结项封存：DPO/KTO/IPO 链路可复现，但 v2 均为 4/9、未接入 4B 主线，不再作为话术提升成果。详见 [PREFERENCE_CLOSEOUT.md](PREFERENCE_CLOSEOUT.md)。

项目已经从“宣称 KTO 8/8 达标”回退到可验证状态，并完成泛化验证：**SFT-v4 + guard-r1.2.1 在 seed 0 的旧 benchmark 为 30/30、全新产品为 40/40；seed 1/2 为 29/30、38/40，剩余失败仅是互动或口语下限。** SFT-v6.1 把两两相似度降到 0.285，但单条只有 25/40；根因是训练目标补了 prompt 没提供的具体痛点/收益。SFT-v6.2 改用接地数据后，生成参考的越界从 100% 降到 0；SFT-v6.2.1 在 r1.2 下旧集 20/30、未见集 30/40。`guard-r1.2.1` 新增时长档位、库存必说、价格槽位、无优惠禁促销和重复长句去重，并修复了“主打2000mAh”被误判为互动词的 claim 漏检。

---

## 阶段状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| 环境准备 | ✅ | Python 3.11、mlx-lm、trl、peft |
| 数据构造 | ✅ | SFT-v4 600+120；新增冻结未见集 40 个产品；SFT-v5 600+120 |
| SFT 7B | ⚠️ | 训练真实发生；v3 4/8，结构/卖点/幻觉/情绪失败 |
| DPO 3B | ⏸️ | 已训练并融合，但 v2 4/9、未接入 4B 主线；2026-12-09 封存 |
| KTO 3B | ⏸️ | 已用 TRL 重训并融合，v2 4/9；2026-12-09 封存 |
| IPO 3B | ⏸️ | 已用 TRL 重训并融合，v2 4/9；2026-12-09 封存 |
| Qwen3.5-4B | ✅ | SFT-v4 + guard-r1.2.1 seed 0 旧集 30/30、未见集 40/40；seed 1/2 未见集 38/40；当前推荐 |
| SFT-v5 | ⚠️ | 已训练并验证权重非零；旧集 23/30、未见集 29/40，未通过替换门槛 |
| SFT-v6 / v6.1 | ⚠️ | 模板和相似度显著改善；v6.1-600 单条旧集 19/30、未见集 25/40，未通过替换门槛 |
| SFT-v6.2 | ⚠️ | 接地数据，生成越界 0；旧集 19/30、未见集 33/40、相似度 0.283，未通过替换门槛 |
| SFT-v6.2.1 | ⚠️ | 稳定卖点句 + 更高互动区间；r1.2 下旧集 20/30、未见集 30/40，未通过替换门槛 |
| 未见产品评估 | ✅ | 40 产品、8 品类，与训练/旧 benchmark 零重叠并冻结 SHA |
| Qwen3.5-9B | ✅ | 本地 bf16；v3.2 基线 7/8，旧 guard 后幻觉 0 但情绪 2.490，仍 7/8 |
| 评估 v1 | ❌ | 跨报告拼数、指标被放宽，已作废 |
| 评估 v2 | ⚠️ | 8 个模型完成 300-token 生成；句长目标已撤销，作为历史口径保留 |
| 评估 v3.2 | ✅ | typed slot 归一化 + 泛化库存/促销 claim + 事实护栏；CI、单条达标率、多样性诊断 |

---

## 已验证事实

- `adapters/sft-7b` 的 LoRA 权重非零，SFT 训练确实发生。
- `adapters/dpo-3b` 的 LoRA 权重非零，DPO 训练确实发生。
- 旧 `adapters/kto-3b`（无 `-lora` 后缀）与 `Qwen/Qwen2.5-3B-Instruct` 逐元素完全一致。
- 旧 `adapters/ipo-3b`（无 `-lora` 后缀）与 `Qwen/Qwen2.5-3B-Instruct` 逐元素完全一致。
- 重训的 `adapters/kto-3b-lora`、`adapters/ipo-3b-lora` 均有非零 LoRA 权重并通过 `verify_training.py`。
- `adapters/qwen3.5-4b-sft-v4` 的 124 个张量、56,813,568 个参数全部非零，max |w| 0.03365，SFT 确实更新了权重。
- README 旧的“DPO”列等于 `eval_SFT优化版v7_20260831_163445.json`。
- README 旧 KTO 列混用了 `eval_KTO模型30条_20260902_173400.json` 与 `eval_KTO模型重新定义_20260903_163535.json`。

---

## 本次修复

| 文件 | 修复 |
|---|---|
| `scripts/kto_train.py` | 改用 TRL `KTOTrainer` + LoRA，训练后校验权重 |
| `scripts/ipo_train.py` | 改用 TRL `DPOTrainer(loss_type="ipo")` + LoRA，训练后校验 |
| `scripts/verify_training.py` | 新增：检测 adapter 是否仍为零 / 模型是否与基座一致 |
| `scripts/fuse_peft.py` | 新增：把 TRL/PEFT LoRA 融合为 mlx-lm 可加载的完整模型 |
| `scripts/eval_pipeline.py` | 评估 v3.2：变量归一化与事实校验分轨、泛化库存/促销 claim、句长降为诊断 |
| `scripts/fact_guard.py` | 结构化事实卡 + 生成后 claim 校验 + 重复退化检测 + 重试/截断/兜底；r1.2 增加四类事实执行检查，r1.2.1 增加重复长句/整块去重 |
| `scripts/eval_pipeline.py` | 修复“主打2000mAh”被“打”字误判为互动词、导致截断数值漏检 |
| `scripts/test_eval_metrics.py` | 指标、gold、slot 归一化和 claim 误报回归测试 |
| `scripts/test_fact_guard.py` | 护栏重试、重复检测、截断修复和事实卡回归测试 |
| `scripts/build_unseen_benchmark.py` | 新增：生成并冻结 40 条未见产品、产品级零重叠的测试集 |
| `scripts/build_sft_v5.py` | 新增：更多句式与安全痛点表达的 SFT-v5 数据 |
| `scripts/build_sft_v6_2.py` | 新增：只使用 prompt 事实的接地 SFT 数据，带词典级 groundedness gate |
| `config_qwen35_sft_v6_2.yaml` / `config_qwen35_sft_v6_2_1.yaml` | 新增：v6.2（448 上下文）/ v6.2.1（384 上下文）LoRA 配置 |
| `scripts/build_human_review.py` | 新增：生成隐藏模型/样本编号的随机盲评包 |
| `scripts/test_datasets.py` | 新增：未见集冻结 SHA、零重叠、SFT-v5 参考话术 8/8 回归 |
| `scripts/rescore_v32.py` | 对已有输出按 v3.2 离线重算 |
| `scripts/run_eval_all.sh` | 新增：同一协议评估全部模型 |
| `scripts/rescore_v3.py` | 新增：对已有输出做 v3 离线重算 |
| `scripts/build_sft_v4.py` | 新增：600+120 条事实一致、产品级切分 SFT 数据 |
| `config_qwen35_sft.yaml` | 新增：Qwen3.5-4B LoRA SFT（batch 1，峰值 12.7GB） |
| `scripts/eval_qwen35_pair.sh` | 新增：4B base / SFT 同 prompt、同 seed 对比 |
| `scripts/report_eval.py` | 新增：CI、单条达标率、输出多样性诊断 |
| 文档 | README/STATUS/PRODUCT/REPORT/PROJECT_LOG 撤销旧结论 |

冒烟测试结果：用 Qwen2.5-1.5B 跑 1 步 KTO/IPO，两个脚本都保存了非零 LoRA 并通过 `verify_training.py`。

3B 重训结果（2026-11-24，MPS + bf16 + max_length=128）：

| 方法 | 数据 | 耗时 | 关键训练指标 | 产物 |
|---|---:|---:|---|---|
| KTO | 200 条二元样本 | 216.6s | loss 0.4948，reward margin 0.0756 | `adapters/kto-3b-lora` |
| IPO | 100 条偏好对 | 144.9s | loss 24.99，reward margin 0.0094 | `adapters/ipo-3b-lora` |

注意：训练指标不等于生成质量；必须以统一评估 v3 为准。

Qwen3.5-4B SFT-v4（2026-11-26）验证 loss：Iter 100 `0.539`、200 `0.362`、300 `0.451`、400 `0.373`、500 `0.394`、600 `0.369`。Iter 300 后回升，最终评估同时比较了 200/300/600，选择幻觉率最低的 final。

---

## 历史 v2 评估结果（已由 v3 取代）

| 模型 | 目标命中 | 关键问题 |
|---|---:|---|
| base-3b | 3/9 | 互动 0.749、结构 2.767、卖点 0.700、幻觉 0.117 |
| kto-3b | 4/9 | 卖点 0.828，但结构 3.267、情绪 2.860、幻觉 0.150 |
| ipo-3b | 4/9 | 卖点 0.839，但结构 3.067、情绪 3.167、幻觉 0.116 |
| dpo-3b | 4/9 | 幻觉 0.036 最好，但结构 2.600、情绪 2.570、卖点 0.767 |
| base-7b | **5/9** | 当前最高；幻觉 0.284、结构 3.167、情绪 2.900 |
| sft-7b | 4/9 | 互动 0.354 达标，但句长 7.18、结构 2.233、幻觉 0.320 |
| qwen3.5-4b | 4/9 | 互动 0.392 达标；卖点 0.733、幻觉 0.152、结构 3.200 |
| qwen3.5-9b | 4/9 | 互动 0.483 最好；但卖点 0.728、幻觉 0.281 |

**结论**：base-7b 仍是当前最强基线；Qwen3.5-4B/9B 没有超过它。3B 偏好优化相对 base-3b 只多命中 1 项，不能证明方法有效。所有模型都未达到 6/9；结构完整度、情绪递进和幻觉是共同短板。

评测口径提示：2026-11-24 的 180-token 报告因 30/30 输出顶到上限、21/90 出现角色标签泄漏而作废。当前正式报告改用 Qwen chat template，输出已无角色泄漏。

## v3.2 当前结果（2026-11-30）

v3.2 撤销平均句长目标，将句长降为诊断；价格/库存值在风格指标中替换为 typed slot，幻觉则用原始输出对 benchmark `facts` 做 claim 级校验，并覆盖 `现货/手慢无/断货/限时福利` 等泛化表达。10 条人工 gold 话术通过 8/8 目标。

| 模型 | 目标命中 | 结构 | 幻觉率 | 关键问题 |
|---|---:|---:|---:|---|
| Qwen3.5-4B base | 7/8 | 0.845 ✅ | 0.729 ❌ | 会编库存/促销 |
| **Qwen3.5-4B SFT-v4 s0** | **8/8** | **0.987 ✅** | **0.044 ✅** | 模板化仍重 |
| Qwen3.5-4B SFT-v4 s1 | **8/8** | 0.976 ✅ | 0.033 ✅ | 模板化仍重 |
| Qwen3.5-9B base | 7/8 | 1.000 ✅ | 0.696 ❌ | 更大模型未解决事实问题 |
| Qwen3.5-9B base + guard | 7/8 | 0.759 ✅ | 0.000 ✅ | 情绪 2.490、输出过长 |
| **Qwen3.5-4B SFT-v4 + guard-r1 s0** | **8/8** | **0.978 ✅** | **0.000 ✅** | 单条 30/30；模板化仍重 |
| Qwen3.5-4B SFT-v5 + guard-r1 s0 | 8/8 | 0.978 ✅ | 0.000 ✅ | 单条 23/30；价格句拼接 |
| Qwen3.5-4B SFT-v4 + guard-r1 / 未见集 | 8/8 | 0.954 ✅ | 0.000 ✅ | 单条 37/40；有产品贴合错误 |
| Qwen3.5-4B SFT-v5 + guard-r1 / 未见集 | 8/8 | 0.970 ✅ | 0.000 ✅ | 单条 29/40；相似度更低但稳定性更差 |
| Qwen2.5 六个模型 | 4/8 | — | — | 结构和 claim 级幻觉失败 |

SFT-v4 的第二个 seed 同样为 8/8，幻觉率 0.033，说明固定 benchmark 上的结果稳定；但句子相似度和产品贴合仍差。SFT-v5 的相似度更低，却牺牲了单条稳定性，当前不能替换。`guard-r1` 本轮旧集没有触发重复；旧 B023 回放则识别到 97 次重复，并用完整句判定改为 57 字安全兜底，说明检测路径有效。详细数字见 [eval_results/V32_RESULTS.md](eval_results/V32_RESULTS.md) 和 [eval_results/UNSEEN_RESULTS.md](eval_results/UNSEEN_RESULTS.md)。

---

## 下一步

1. 完成 `human_review/unseen-v1-v4-vs-v5/review_packet.md` 的 80 条人工盲评，先看产品贴合、自然度和最低分，而不是均值。
2. 如果人工评分确认产品贴合是主要短板，再做 SFT-v6：分离事实/价格句与痛点句的训练分布，并加入产品贴合检查。
3. 自动指标增加“痛点-产品相关性”诊断，避免“蜂蜜怕太苦”这类错误继续被 8/8 掩盖。
4. SFT-v5 保留为实验产物，不切主线；未见集保持冻结，不用它继续调 prompt。
5. 继续保留 `gold_scripts`、数据冻结 SHA、回归测试和同协议报告，不接受跨报告拼数字。

---

## 环境

| 组件 | 版本 |
|---|---|
| Python | 3.11.15 |
| mlx-lm | 0.31.3 |
| transformers | 5.16.1 |
| trl | 1.12.0 |
| peft | 0.20.0 |
| 硬件 | Mac Mini M4, 24GB unified memory |
