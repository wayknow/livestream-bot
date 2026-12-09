# 人工盲评流程

1. 用 `scripts/build_human_review.py` 从同 benchmark 的多个报告生成盲评包。
2. 评审者只打开 `review_packet.md` 和 `scores.csv`，不要打开 `KEY_DO_NOT_SHARE.json`。
3. 每条话术按自然度、事实准确、产品贴合、说服力、无重复/模板感五个维度打 1–5 分。
4. 汇总时再按 key 还原模型；至少比较均值、单条最低分和严重失败率（任一维度 ≤2）。

事实准确只对照题目输入，不要求主播补充输入中没有的信息。产品贴合专门检查“投影仪怕直播声太吵”“床品怕衣服贴腿”这类模板错配。

## 当前主线粗看

- 主线 `SFT-v4 + guard-r1.2.1` 的 20 条快速评审包：`human_review/mainline-r1.2.1-preview-20/review_packet.md`
- 只评自然度、产品贴合度和一句备注即可；事实准确性已单独审计。
