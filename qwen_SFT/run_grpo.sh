#!/usr/bin/env bash
set -euo pipefail

PY=/opt/conda/envs/qwen/bin/python
PROJ=/mnt/guest/project/qwen_demo

# Default to physical GPU 3; override CUDA_VISIBLE_DEVICES if needed.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
export CLUE_EMBEDDER_PATH=${CLUE_EMBEDDER_PATH:-/mnt/share/model/Qwen3-Embedding-0.6B}

"$PY" "$PROJ/qwen_SFT/train_grpo.py" \
  --model /mnt/guest/model/Qwen2.5-Omni-3B \
  --sft_adapter /mnt/guest/project/qwen_demo/qwen_SFT/output/sft_20261019_gpu2_3_sdpa_cached/checkpoint-final \
  --data_root /mnt/share/dataset/MER2025/mer2025 \
  --annotation_file /mnt/guest/dataset/mer2025_rewrite_clue/track3_train_mercaptionplus_rewrite_filtered.audit.csv \
  --label_file /mnt/guest/source_code/AffectGPT-master/AffectGPT-master/AffectGPT-RL/dataset/mercaptionplus-emotion.csv \
  --sample_size 1000 \
  --seed 42 \
  --output_dir "$PROJ/qwen_SFT/grpo_output_qwen_grpo_oppo_gpu3" \
  --max_steps 20000 \
  --steps_per_epoch 1000 \
  --warmup_steps 250 \
  --max_new_tokens 256 \
  --beta 0.04 \
  --epsilon 0.2 \
  "$@"
