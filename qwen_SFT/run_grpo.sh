#!/usr/bin/env bash
set -euo pipefail

PY=/opt/conda/envs/qwen/bin/python
PROJ=/mnt/guest/project/qwen_demo

# Default to physical GPU 3; override CUDA_VISIBLE_DEVICES before launch if needed.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}

"$PY" "$PROJ/qwen_SFT/train_grpo.py" \
  --model /mnt/guest/model/Qwen2.5-Omni-3B \
  --sft_adapter /mnt/guest/model/sft-qwen-mer2025 \
  --data_root /mnt/share/dataset/MER2025/mer2025 \
  --output_dir "$PROJ/qwen_SFT/grpo_output" \
  "$@"
