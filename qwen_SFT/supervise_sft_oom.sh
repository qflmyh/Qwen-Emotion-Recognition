#!/usr/bin/env bash
set -euo pipefail

# Watch the active single-GPU SFT run. On a confirmed CUDA OOM, restart it
# from the beginning on GPUs 2 and 3. The trainer currently writes no resumable
# checkpoint until completion, so an OOM retry cannot resume mid-epoch.
PID_TO_WATCH="${1:?Usage: supervise_sft_oom.sh PID SINGLE_LOG FALLBACK_OUTPUT}"
SINGLE_LOG="${2:?Usage: supervise_sft_oom.sh PID SINGLE_LOG FALLBACK_OUTPUT}"
FALLBACK_OUTPUT="${3:?Usage: supervise_sft_oom.sh PID SINGLE_LOG FALLBACK_OUTPUT}"
PROJECT="/mnt/guest/project/qwen_demo"
FALLBACK_LOG="${FALLBACK_OUTPUT}/train.log"

while kill -0 "${PID_TO_WATCH}" 2>/dev/null; do
    sleep 10
done

if ! rg -qi 'CUDA out of memory|out of memory|CUDNN_STATUS_ALLOC_FAILED|CUBLAS_STATUS_ALLOC_FAILED' "${SINGLE_LOG}"; then
    exit 0
fi

mkdir -p "${FALLBACK_OUTPUT}"
echo "Detected CUDA OOM in PID ${PID_TO_WATCH}; restarting SFT on GPUs 2,3." | tee -a "${FALLBACK_LOG}"
CUDA_VISIBLE_DEVICES=2,3 PYTHONUNBUFFERED=1 OUTPUT_DIR="${FALLBACK_OUTPUT}" \
    /bin/bash "${PROJECT}/qwen_SFT/run_lora.sh" \
    --attn_impl sdpa --batch_size 2 >>"${FALLBACK_LOG}" 2>&1
