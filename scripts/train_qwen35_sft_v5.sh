#!/usr/bin/env bash
set -euo pipefail

# Qwen3.5-4B LoRA SFT-v5. Batch 1 is the verified setting for a 24GB M4.
#
#   conda activate mlx
#   bash scripts/train_qwen35_sft_v5.sh

python -m mlx_lm lora -c config_qwen35_sft_v5.yaml
