# 偏好优化（DPO / KTO / IPO）结项说明

**结项日期**：2026-12-09<br>
**状态**：⏸️ 封存（工程链路已完成，算法效果未证实，不再作为主线继续）<br>
**结论**：偏好优化这条线可以作为“后训练算法练手”结项，但不能作为“话术风格提升”的成果继续汇报。

---

## 1. 为什么结项

- **工程上完成了**：DPO、KTO、IPO 都真实训练过，adapter 权重非零，有训练 manifest 和权重校验，链路可复现。
- **算法上没证实**：三个方法在 v2 九项指标上都是 4/9，只比 base-3b 的 3/9 多 1 项，仍低于 base-7b 的 5/9；没有 pairwise win rate 证明它们比 SFT 更讨喜。
- **业务上没接上**：所有偏好产物都基于 `Qwen2.5-3B-Instruct`，当前主线是 `Qwen3.5-4B + SFT-v4`。仓库里没有任何 4B 的 DPO/KTO/IPO adapter，继续训练 3B 不会改善主线。
- **数据不足以学到风格**：100 对偏好、去重后只有 37 个 prompt，rejected 100% 是同一个“说明书”模板。模型学到的是“别写说明书”，不是“哪种直播表达更好”。

因此决定：**在现有 3B + 100 对数据上停止投入，标记为封存；如未来重启，按第 5 节的条件作为新实验重做，而不是接着训。**

---

## 2. 已完成的内容

| 方法 | 基座 | 数据 | 训练 | 产物 |
|---|---|---|---|---|
| DPO | `Qwen/Qwen2.5-3B-Instruct` | 100 对 | 3 epoch，CPU，LoRA r=8/alpha=16，beta=0.1 | `adapters/dpo-3b`、`fused_model/dpo-3b` |
| KTO | `Qwen/Qwen2.5-3B-Instruct` | 200 条二元样本（100 对展开） | 1 epoch，50 step，MPS bf16，LoRA，loss 0.4948 | `adapters/kto-3b-lora` |
| IPO | `Qwen/Qwen2.5-3B-Instruct` | 100 对 | 1 epoch，25 step，MPS bf16，LoRA，loss 24.99 | `adapters/ipo-3b-lora` |
| PPO / Reward Model | — | — | 仅脚本骨架，未形成有效结果 | `scripts/ppo_train.py`、`scripts/reward_model_train.py` |

真实完成的部分：

- `scripts/kto_train.py` 使用 TRL `KTOTrainer`，`scripts/ipo_train.py` 使用 `DPOTrainer(loss_type="ipo")`，不再是旧版 `torch.no_grad().item()` 的假梯度实现。
- 训练后自动调用 `scripts/verify_training.py`，adapter 仍为零会直接失败。
- `training_manifest.json` 记录了数据量、global step、loss、adapter sha256、超参，可追溯。
- 旧的 `adapters/kto-3b`、`adapters/ipo-3b`（无 `-lora` 后缀）与基座逐元素一致，已确认无效；有效产物是带 `-lora` 后缀的两个 adapter。

---

## 3. 关键证据

### 3.1 指标结果（v2，九项）

| 模型 | 通过 |
|---|---:|
| base-7b | 5/9 |
| base-3b | 3/9 |
| DPO-3b | 4/9 |
| KTO-3b | 4/9 |
| IPO-3b | 4/9 |

来源：`eval_results/eval_v2_*_20261125_*.json`。三个偏好模型相对 base-3b 只多命中 1 项，不能证明方法稳定有效。

### 3.2 偏好数据质量

对 `data/dpo.jsonl` 的统计：

- 100 对，去重后只有 **37 个不同 prompt**
- rejected **100/100** 含“欢迎下单”，**100/100** 含“经过测试”，全部是同一个说明书模板
- chosen 平均 **68.7 字**，但 prompt 都写“生成1分钟直播话术”
- **44/100** 的 chosen 直接含“扣1”

这说明偏好任务过易：rejected 是人工造的稻草人，SFT 已经能避开；模型没有机会学习细粒度的风格差异。

### 3.3 训练与评估的实现问题

- DPO 脚本直接加载 `Qwen2.5-3B-Instruct` 基座，不是“SFT 后接 DPO”，因此没有继承任何 SFT 风格。
- KTO 的 `max_length=128`。当前一条 1 分钟话术约 135 字，prompt + completion 很可能被截断，KTO 看到的是不完整话术。
- 评估只有九项绝对指标，没有 pairwise win rate，无法回答“DPO 输出是否比 SFT 输出更好”。

---

## 4. 资产处置

保留，不删除：

- `scripts/dpo_train.py`、`scripts/kto_train.py`、`scripts/ipo_train.py`：作为可复现的算法样例。
- `scripts/verify_training.py`、`scripts/fuse_peft.py`：对后续任何偏好实验都有复用价值。
- `adapters/*-lora`、`adapters/dpo-3b`、`fused_model/*-3b`：作为历史产物保留，不再作为推荐模型。
- `data/dpo.jsonl`：仅作为旧实验数据保留，不建议用于新训练。

---

## 5. 重启条件

如果未来要把偏好优化重新接回主线，必须同时满足：

1. **起点正确**：从 `Qwen3.5-4B + SFT-v4` 采样，而不是 base-3B。
2. **数据是 on-policy**：同一 prompt 下由当前 SFT 模型生成 2–4 条候选，再构造偏好，而不是人工固定 chosen/rejected。
3. **偏好标签可信**：至少包含真实人工比较；不能用“说明书模板”当唯一 rejected。
4. **规模与去重**：不少于 200 对、50 个不同 prompt，且与 benchmark/未见集零重叠。
5. **不截断**：`max_length` 覆盖完整话术，训练前抽查 token 长度分布。
6. **评估对路**：主指标改为 pairwise win rate（DPO/KTO vs SFT），辅以事实审计和多样性诊断；跑 2–3 个 seed 并报告均值与区间。
7. **决策规则先写死**：例如 win rate 置信区间下界 > 50% 且事实审计不退化，才允许替换主线。

---

## 6. 相关文档

- 训练与审计细节：[AUDIT.md](AUDIT.md)
- 方法对比：[PREFERENCE_METHODS.md](PREFERENCE_METHODS.md)
- 当前主线状态：[STATUS.md](STATUS.md)
- 历史报告：[REPORT.md](REPORT.md)
