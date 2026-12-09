# 直播话术助手（Livestream Script Assistant）

基于 QLoRA SFT + 偏好优化的直播带货话术生成实验。输入产品信息，输出主播风格的带货文案。

**硬件要求**：24GB Mac Mini（Apple Silicon）<br>
**正式评估**：Qwen2.5 六个模型 + Qwen3.5-4B/9B；当前协议 v3.2<br>
**当前最好**：`Qwen3.5-4B + SFT-v4 + guard-r1.2.1` **8/8**（v3.2，seed 0，幻觉 0）；旧 benchmark 单条 30/30，冻结未见集单条 40/40；seed 1/2 为旧集 29/30、未见集 38/40。时长串档、库存漏报、价格槽位混淆、无优惠促销四类问题均为 0。SFT-v5/v6/v6.1/v6.2/v6.2.1 均未通过替换门槛；v6.2 的接地数据把越界痛点降到 0，未见集单条 33/40

> **审计说明**：旧版“KTO 8/8 指标达标”的结论已撤销。旧 KTO/IPO 权重与基座逐元素一致，旧评估数字由多次报告拼接而成。v3.2 又修正了 `现货/手慢无/断货/限时福利` 等泛化事实 claim 的漏检，因此早期的 0 幻觉数字不能直接引用。当前结论只来自同一 benchmark、同一 prompt 版本、同一生成参数的报告。最新结果见 [V62_RESULTS.md](eval_results/V62_RESULTS.md)，SFT-v4 历史结果见 [V3_SFT_V4_RESULTS.md](eval_results/V3_SFT_V4_RESULTS.md)。偏好优化线已于 2026-12-09 结项封存：链路跑通但效果未证实、未接入 4B 主线，见 [PREFERENCE_CLOSEOUT.md](PREFERENCE_CLOSEOUT.md)。

## 当前状态

| 环节 | 状态 | 说明 |
|---|---|---|
| 数据 | ✅ | 旧数据 170/30/100；新增 SFT-v4 600 train + 120 valid，产品级切分 |
| SFT 7B LoRA | ⚠️ | 训练真实发生；v2 4/9，未优于 base-7b 的 5/9 |
| 融合模型 | ✅ | `fused_model/livestream-7b-sft` |
| DPO 3B LoRA | ⏸️ | 已训练并融合，但 v2 4/9、未接入 4B 主线；已封存，见 `PREFERENCE_CLOSEOUT.md` |
| KTO 3B | ⏸️ | 已用 TRL 重训并融合，v2 4/9；已封存，见 `PREFERENCE_CLOSEOUT.md` |
| IPO 3B | ⏸️ | 已用 TRL 重训并融合，v2 4/9；已封存，见 `PREFERENCE_CLOSEOUT.md` |
| Qwen3.5-4B | ✅ | v3.2 基线 7/8；SFT-v4 + guard-r1.2.1 seed 0 旧集 30/30、未见集 40/40，seed 1/2 未见集 38/40；SFT-v5/v6/v6.1/v6.2/v6.2.1 未通过替换门槛 |
| Qwen3.5-9B | ✅ | v3.2 基线 7/8；旧 guard 后幻觉 0，但情绪 2.490，仍 7/8 |
| 统一评估 v3.2 | ✅ | 泛化库存/促销 claim + 事实护栏 + 95% CI + 单条达标率 + 多样性诊断 |

## 目录结构

```text
livestream-bot/
├── README.md
├── AUDIT.md                 # 审计与修复记录（先读这个）
├── PRODUCT.md
├── STATUS.md
├── PROJECT_LOG.md
├── PREFERENCE_METHODS.md
├── REPORT.md
├── config.yaml
├── config_qwen35_sft.yaml   # Qwen3.5-4B SFT-v4 LoRA 配置
├── config_qwen35_sft_v5.yaml
├── human_review/            # 隐藏模型编号的盲评包与评分表
├── data/
│   ├── train.jsonl          # 170 条 SFT 训练集
│   ├── valid.jsonl          # 30 条 SFT 验证集
│   ├── dpo.jsonl            # 100 条偏好对
│   ├── gold_scripts.jsonl   # 10 条人工 gold 话术
│   ├── sft_v4/              # 600 train + 120 valid，事实一致、产品级切分
│   ├── sft_v5/              # 更丰富句式；未通过替换门槛
│   ├── benchmark_prompts.jsonl
│   └── benchmark_unseen_prompts.jsonl  # 40 个冻结未见产品
├── scripts/
│   ├── generate_data.py
│   ├── dpo_train.py
│   ├── kto_train.py         # TRL KTOTrainer + 权重校验
│   ├── ipo_train.py         # TRL DPOTrainer(loss_type=ipo) + 权重校验
│   ├── verify_training.py   # 检测 adapter/模型是否真的变化
│   ├── fuse_peft.py         # PEFT LoRA → 完整模型，供 mlx-lm 推理
│   ├── eval_pipeline.py     # 评估协议 v3.2
│   ├── fact_guard.py        # 结构化事实卡 + 生成后 claim 护栏
│   ├── test_eval_metrics.py # 指标回归测试
│   ├── test_fact_guard.py   # 护栏回归测试
│   ├── build_sft_v4.py      # 构造 SFT-v4
│   ├── build_sft_v5.py      # 构造 SFT-v5
│   ├── build_unseen_benchmark.py
│   ├── build_human_review.py
│   ├── train_qwen35_sft.sh
│   ├── train_qwen35_sft_v5.sh
│   ├── eval_qwen35_pair.sh  # base / SFT 同协议对比
│   ├── report_eval.py       # CI、单条达标率、多样性报告
│   ├── rescore_v3.py        # 旧 v2 输出离线重算
│   ├── rescore_v32.py       # 现有 v3 输出按 v3.2 离线重算
│   ├── test_datasets.py
│   ├── run_eval_all.sh
│   └── train_preferences.sh
├── adapters/
│   ├── README.md            # 旧 KTO/IPO 产物为何无效
│   ├── sft-7b/
│   ├── dpo-3b/
│   ├── kto-3b-lora/
│   └── ipo-3b-lora/
├── fused_model/
│   ├── livestream-7b-sft/
│   ├── dpo-3b/
│   ├── kto-3b/
│   └── ipo-3b/
└── eval_results/            # v1/v2 仅历史；V32_RESULTS.md 是当前结论
```

## 快速开始

```bash
conda activate mlx
cd /Users/xiaoxiao/work/finetuning/livestream-bot
```

### 生成话术（Qwen3.5-4B + SFT-v4）

```bash
python -m mlx_lm generate \
  --model /Users/xiaoxiao/work/finetuning/models/Qwen3.5-4B \
  --adapter-path ./adapters/qwen3.5-4b-sft-v4 \
  --system-prompt '你是一位抖音直播带货话术专家。短句为主，每句不超过15字；互动句占比30%–50%；结构为痛点场景→解决方案→价格说明→行动指令；价格、数量、库存、时间、优惠等具体信息只能来自用户输入，用户没给就省略或说价格以直播间为准。' \
  --prompt '产品：充电宝；卖点：20000mAh、快充、轻便；时长：1分钟；价格：99元' \
  --max-tokens 300 \
  --temp 0.7 \
  --top-p 0.9
```

注意：生成时必须使用 `livestream-v3` system prompt（见 `scripts/eval_pipeline.py`），否则报告不可比。

### 偏好优化复现（已封存，仅作算法样例）

> 该线已于 2026-12-09 结项：工程链路可复现，但效果未证实、未接入当前主线。
> 结论与重启条件见 [PREFERENCE_CLOSEOUT.md](PREFERENCE_CLOSEOUT.md)。以下命令只用于复现历史实验，不建议直接用于新训练。

```bash
# KTO + IPO，默认 Qwen2.5-3B-Instruct + LoRA（24GB M4 已验证配置）
DEVICE=mps DTYPE=bfloat16 EPOCHS=1 MAX_LENGTH=128 bash scripts/train_preferences.sh

# 训练后必须通过权重校验；仍为零会直接报错
python scripts/verify_training.py --adapter adapters/kto-3b-lora
python scripts/verify_training.py --adapter adapters/ipo-3b-lora
```

### 统一评估

```bash
# 指标与护栏回归测试（不需要 Metal）
python scripts/test_eval_metrics.py
python scripts/test_fact_guard.py

# 4B base 与 SFT-v4，同 prompt、seed、30 条 benchmark、300 token
SEED=0 SAMPLES=30 MAX_TOKENS=300 bash scripts/eval_qwen35_pair.sh

# 同一个对比，但开启事实卡和生成后护栏
SEED=0 SAMPLES=30 MAX_TOKENS=300 STRICT_FACTS=1 bash scripts/eval_qwen35_pair.sh

# 输出 CI、单条达标率、句级唯一率和两两相似度
python scripts/report_eval.py \
  eval_results/eval_v3_qwen3.5-4b-sft-v32-r1-guard-s0_*.json

# 冻结未见产品集，并在其上比较 SFT-v4 / SFT-v5
python scripts/build_unseen_benchmark.py
python scripts/report_eval.py \
  eval_results/eval_v3_qwen3.5-4b-sft-v4-unseen-v1-s0_*.json \
  eval_results/eval_v3_qwen3.5-4b-sft-v5-unseen-v1-s0_*.json

# 对已有 v3 输出做 v3.2 离线重算（不重新生成）
python scripts/rescore_v32.py
```

## 评估协议 v3.2

| 指标 | 定义 | 目标 |
|---|---|---|
| 互动句占比 | 含互动词的句子数 / 总句数 | 0.30–0.60 |
| 口语词占比 | 口语词出现次数 / 总字数 | ≥0.02 |
| 结构覆盖 | 只要求 prompt 实际提供的模块：基础痛点/方案/行动，有价格才要求价格锚定，有库存/限时优惠才要求限时福利 | ≥0.75 |
| 卖点覆盖率 | 中文数字/单位/常见同义表达归一化后的卖点命中数 | ≥0.80 |
| 幻觉率 | 无依据或与事实表冲突的 claim / 唯一 claim 数；含泛化库存/促销表达 | ≤0.10 |
| 情绪递进 | 平静→兴奋→急促；按单条通过率统计 | ≥3.5 且 ≥70% 样本通过 |
| 口头禅重复度 | 最高频口头禅次数 / 总句数 | ≤0.30 |
| 流畅度 | 默认规则评分；传 `--judge-model` 才用 LLM | ≥3.5 |

平均句长仍会记录，但只作为诊断，不计入目标或通过数。价格、库存等变量在风格指标中替换为 `<PRICE>` / `<COUNT>` typed slot；幻觉校验始终使用原始输出和 benchmark 的 `facts` 字段，未提供的事实用 `null` 表示。

每份 v3.2 报告都会记录 `metric_version`、`prompt_version`、`git_commit`、`git_dirty`、`evaluator_sha256`、`benchmark_sha256`、事实表、模型路径、adapter 路径和生成参数。不要跨版本或跨生成参数拼数字。

## 当前 v3.2 结果（2026-11-30，30 条）

| 模型 | 目标命中 | 结构 | 幻觉率 | 说明 |
|---|---:|---:|---:|---|
| Qwen3.5-4B base | 7/8 | 0.845 ✅ | 0.729 ❌ | 会编库存/促销；情绪达标 |
| **Qwen3.5-4B SFT-v4 s0** | **8/8** | **0.987 ✅** | **0.044 ✅** | seed 1 幻觉 0.033；模板化仍重 |
| **Qwen3.5-4B SFT-v4 + guard-r1 s0** | **8/8** | **0.978 ✅** | **0.000 ✅** | 单条 30/30；重复检测有回放验证，本轮未触发 |
| **Qwen3.5-4B SFT-v4 + guard-r1.2 s0** | **8/8** | **0.987 ✅** | **0.000 ✅** | 旧集单条 30/30、未见集 39/40；四类事实问题 0 |
| **Qwen3.5-4B SFT-v4 + guard-r1.2.1 s0** | **8/8** | **0.987 ✅** | **0.000 ✅** | 旧集 30/30、未见集 40/40；重复长句去重；三组 seed 事实审计均为 0 |
| Qwen3.5-4B SFT-v4 + guard-r1.2.1 s1/s2 | 8/8 | 0.975–0.987 ✅ | 0.000 ✅ | 旧集 29/30、未见集 38/40；失败仅为互动/口语下限 |
| SFT-v6.1-600 + guard-r1.1 s0 | 8/8 | 0.928 ✅ | 0.000 ✅ | 单条 19/30；模板显著下降但稳定性回退 |
| SFT-v6.2-600 + guard-r1.1 s0 | 8/8 | 0.962 ✅ | 0.000 ✅ | 接地数据，越界 0；旧集单条 19/30、未见集 33/40 |
| SFT-v6.2.1-600 + guard-r1.1 s0 | 8/8 | 0.921 ✅ | 0.000 ✅ | 稳定卖点句；旧集单条 25/30、未见集 29/40 |
| SFT-v6.2.1-600 + guard-r1.2 s0 | 8/8 | 0.947 ✅ | 0.000 ✅ | 旧集单条 20/30、未见集 30/40；事实问题 0，但风格稳定性仍不及 v4 |
| Qwen3.5-9B base | 7/8 | 1.000 ✅ | 0.696 ❌ | 更大模型未解决事实一致性 |
| Qwen3.5-9B base + guard | 7/8 | 0.759 ✅ | 0.000 ✅ | 幻觉解决，但情绪 2.490、输出过长 |
| Qwen2.5 六个模型 | 4/8 | — | — | 历史 v2/v3 结果，未按 v3.2 重跑 |

详细数字、护栏触发次数、450-token 实验和 caveat 见 [eval_results/V32_RESULTS.md](eval_results/V32_RESULTS.md)。未见产品与 SFT-v5 结果见 [eval_results/UNSEEN_RESULTS.md](eval_results/UNSEEN_RESULTS.md)，SFT-v6/v6.1 见 [eval_results/V61_RESULTS.md](eval_results/V61_RESULTS.md)。结论：**SFT-v4 + guard-r1.2.1 仍是当前方案；seed 0 旧集 30/30、未见集 40/40，seed 1/2 未见集 38/40，三组 seed 四类事实问题均为 0。自动指标已稳定，后续重点转人工粗看中的模板感和产品贴合。SFT-v6.2/v6.2.1 暂不替换。**

## 文档

- [评估协议 v3.2](eval_results/V3_PROTOCOL.md)
- [最新结果与事实护栏](eval_results/V32_RESULTS.md)
- [未见产品泛化与 SFT-v5](eval_results/UNSEEN_RESULTS.md)
- [SFT-v6/v6.1 结果与决策](eval_results/V61_RESULTS.md)
- [SFT-v6.2/v6.2.1 接地实验与决策](eval_results/V62_RESULTS.md)
- [审计与修复记录](AUDIT.md)
- [产品描述与数据格式](PRODUCT.md)
- [开发状态](STATUS.md)
- [项目决策日志](PROJECT_LOG.md)
- [偏好优化方法](PREFERENCE_METHODS.md)
- [偏好优化结项说明](PREFERENCE_CLOSEOUT.md)
- [项目报告](REPORT.md)

## Tech Stack

- 训练：mlx-lm（SFT）、TRL + PyTorch（DPO/KTO/IPO）
- 基座：Qwen2.5-7B/3B-Instruct、Qwen3.5-4B/9B
- 评估：规则引擎 + 可选本地 LLM 流畅度裁判
- 硬件：Mac Mini M4，24GB unified memory
