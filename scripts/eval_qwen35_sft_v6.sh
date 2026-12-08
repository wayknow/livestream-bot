#!/usr/bin/env bash
set -euo pipefail

# Evaluate SFT-v6 on the legacy benchmark and the frozen unseen benchmark with
# the same guard-r1 protocol used by the current SFT-v4 mainline.

SEED="${SEED:-0}"
MAX_TOKENS="${MAX_TOKENS:-300}"
MODEL="${MODEL:-$HOME/work/finetuning/models/Qwen3.5-4B}"
ADAPTER="${ADAPTER:-adapters/qwen3.5-4b-sft-v6}"
PYTHON="${PYTHON:-python}"

"$PYTHON" scripts/eval_pipeline.py \
  --model "$MODEL" \
  --adapter "$ADAPTER" \
  --name "qwen3.5-4b-sft-v6-old-v32-r1-guard-s${SEED}" \
  --samples 30 --max-tokens "$MAX_TOKENS" --seed "$SEED" \
  --strict-facts --save

"$PYTHON" scripts/eval_pipeline.py \
  --model "$MODEL" \
  --adapter "$ADAPTER" \
  --benchmark data/benchmark_unseen_prompts.jsonl \
  --name "qwen3.5-4b-sft-v6-unseen-v1-s${SEED}" \
  --samples 40 --max-tokens "$MAX_TOKENS" --seed "$SEED" \
  --strict-facts --save

echo "Legacy report:"
ls -t eval_results/eval_v3_qwen3.5-4b-sft-v6-old-v32-r1-guard-s${SEED}_*.json | head -1
echo "Unseen report:"
ls -t eval_results/eval_v3_qwen3.5-4b-sft-v6-unseen-v1-s${SEED}_*.json | head -1
