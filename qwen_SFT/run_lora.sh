#!/usr/bin/env bash
# AffectGPT-R1 cold-start SFT configuration for Qwen2.5-Omni.
set -euo pipefail

PY=${PYTHON:-/opt/conda/envs/qwen/bin/python}
PROJ=/mnt/guest/project/qwen_demo
DATA=${DATASET:-$PROJ/qwen_SFT/data/mer2025_train_hybrid.jsonl}
MODEL=${MODEL:-/mnt/guest/model/Qwen2.5-Omni-3B}
OUTPUT=${OUTPUT_DIR:-$PROJ/qwen_SFT/output}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
export PYTHONUNBUFFERED=1
NUM_GPUS=${NUM_GPUS:-$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")}

# Rebuild stale caches that predate the joint video/audio SFT format.
if [[ ! -s "$DATA" ]] || ! grep -q '"videos"' "$DATA" || ! grep -q '<think>' "$DATA"; then
  echo "[run_lora] preparing MER-Caption+ video dataset -> $DATA"
  "$PY" "$PROJ/prepare_data.py" --root /mnt/share/dataset/MER2025/mer2025 \
    --task hybrid --out "$DATA"
fi

TRAINER=("$PROJ/qwen_SFT/train_lora.py" --model "$MODEL" --dataset "$DATA" --output_dir "$OUTPUT" "$@")
if (( NUM_GPUS > 1 )); then
  exec "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" "${TRAINER[@]}"
else
  exec "$PY" "${TRAINER[@]}"
fi
