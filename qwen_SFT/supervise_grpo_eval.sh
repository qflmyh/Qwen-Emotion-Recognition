#!/usr/bin/env bash
set -euo pipefail

PROJ=/mnt/guest/project/qwen_demo
TRAIN_PID=${1:?pass the torch.distributed.run PID}
TRAIN_LOG="$PROJ/qwen_SFT/grpo_output_20261021_2gpu_corrected.log"
ADAPTER="$PROJ/qwen_SFT/grpo_output_20261021_2gpu/checkpoint-final"
EVAL_DIR="$PROJ/qwen_SFT/mer_unibench_eval/grpo_20261021_emotion_only"
EVAL_LOG="$PROJ/qwen_SFT/mer_unibench_eval/grpo_20261021_auto.log"
PY=/opt/conda/envs/qwen/bin/python

mkdir -p "$EVAL_DIR"
echo "Waiting for GRPO process $TRAIN_PID to finish successfully: $(date -Is)" >> "$EVAL_LOG"
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  sleep 60
done

if ! grep -Fq "Training complete: $ADAPTER" "$TRAIN_LOG"; then
  echo "GRPO process ended without a successful completion marker; evaluation not started: $(date -Is)" >> "$EVAL_LOG"
  exit 1
fi

if [[ ! -d "$ADAPTER" ]]; then
  echo "Final adapter is missing: $ADAPTER; evaluation not started: $(date -Is)" >> "$EVAL_LOG"
  exit 1
fi

echo "GRPO completed; starting MER-UniBench emotion-only evaluation on physical GPU3: $(date -Is)" >> "$EVAL_LOG"
cd "$PROJ"
export CUDA_VISIBLE_DEVICES=3
"$PY" qwen_SFT/evaluate_mer_unibench.py \
  --dataset_root /mnt/share/dataset/mer-unibench \
  --model /mnt/guest/model/Qwen2.5-Omni-3B \
  --adapter "$ADAPTER" \
  --output "$EVAL_DIR/predictions.jsonl" \
  --emotion_only --attn_impl sdpa \
  >> "$EVAL_LOG" 2>&1

echo "Inference complete; scoring with AffectGPT MER-UniBench metrics: $(date -Is)" >> "$EVAL_LOG"
"$PY" qwen_SFT/score_mer_unibench.py \
  --predictions "$EVAL_DIR/predictions.jsonl" \
  --output "$EVAL_DIR/metrics.json" \
  --model /mnt/guest/model/Qwen2.5-Omni-3B \
  --batch_size 8 \
  >> "$EVAL_LOG" 2>&1

echo "MER-UniBench evaluation and scoring complete: $(date -Is)" >> "$EVAL_LOG"
