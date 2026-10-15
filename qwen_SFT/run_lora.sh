#!/usr/bin/env bash
# Qwen2.5-Omni-3B thinker LoRA SFT 一键启动脚本
set -euo pipefail

# qwen conda 环境（内含 ms-swift / transformers / peft / qwen_omni_utils / decord）
PY=/opt/conda/envs/qwen/bin/python
PROJ=/mnt/guest/project/qwen_demo
DATA=$PROJ/qwen_SFT/data/mer2025_train_hybrid.jsonl

# 选卡：默认使用物理 GPU3；可 export CUDA_VISIBLE_DEVICES=0 覆盖
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}

# 数据不存在时先生成（hybrid：track2 标签 + track3 描述）
if [ ! -f "$DATA" ]; then
  echo "[run_lora] preparing dataset -> $DATA"
  "$PY" "$PROJ/prepare_data.py" --task hybrid --out "$DATA"
fi

"$PY" "$PROJ/qwen_SFT/train_lora.py" \
  --model /mnt/guest/model/Qwen2.5-Omni-3B \
  --dataset "$DATA" \
  --output_dir "$PROJ/qwen_SFT/output" \
  "$@"
