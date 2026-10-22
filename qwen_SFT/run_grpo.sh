#!/usr/bin/env bash
set -euo pipefail

PY=/opt/conda/envs/qwen/bin/python
PROJ=/mnt/guest/project/qwen_demo

# Default to physical GPUs 2 and 3; override CUDA_VISIBLE_DEVICES if needed.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,3}

"$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
  "$PROJ/qwen_SFT/train_grpo.py" \
  --model /mnt/guest/model/Qwen2.5-Omni-3B \
  --sft_adapter /mnt/guest/project/qwen_demo/qwen_SFT/output/sft_20261019_gpu2_3_sdpa_cached/checkpoint-final \
  --data_root /mnt/share/dataset/MER2025/mer2025 \
  --output_dir "$PROJ/qwen_SFT/grpo_output_20261021_2gpu" \
  --max_steps 10000 \
  --steps_per_epoch 500 \
  --warmup_steps 250 \
  "$@"
