# MER2025-OV multimodal GRPO

`train_grpo.py` implements the released AffectGPT-RL Stage 2 objective for the
Qwen2.5-Omni 3B model. It starts from the final SFT adapter at
`qwen_SFT/output/sft_20261019_gpu2_3_sdpa_cached/checkpoint-final` and keeps the
SFT audio/video emotion adapters trainable together with the Thinker LoRA.
The audio tower and visual tower remain frozen.

The dataset is a deterministic 1,000-row subset of the filtered
`track3_train_mercaptionplus_rewrite_filtered.audit.csv`, restricted to rows
with both visual and audio cues, a matching open-vocabulary label, and usable
audio/video files. Labels are loaded from
`AffectGPT-RL/dataset/mercaptionplus-emotion.csv`.

For every prompt, four completions are sampled. The answer reward is the
official emotion-wheel level-1 macro F1 averaged over the five wheels. A
malformed answer receives zero accuracy reward. Completions use
`<think>...</think><answer>label1, label2, ...</answer>`; the complete think
text is scored separately against the visual and audio cue references with the
OPPO-style embedding coverage reward. The released P3 length penalty is applied
when the predicted label count is larger than the gold count:

`EW_F1 * log(number of gold labels) / log(number of predicted labels)`.

There is no standalone format bonus. The total reward is
`R_answer + 0.5 * (R_visual + R_audio) / 2`. Group rewards are standardized
to advantages. Following OPPO, the optimizer now uses a frozen SFT reference
LoRA adapter with `beta=0.04` for the reference-policy KL term and
`epsilon=0.2` for PPO/GRPO ratio clipping. The audio/video emotion adapters
remain trainable; the reference shares the same base backbone. As in OPPO's
configured `num_iterations=1`, each sampled group receives one optimizer
update, so the old-policy ratio starts at 1 and epsilon clipping is present in
the objective but does not constrain that single on-policy update. The KL term
against the SFT reference remains active.

The 3B project configuration retains the core settings where they remain
useful: `num_generations=4`, `max_new_tokens=256` for think-plus-answer
completions, `learning_rate=1e-5`, `warmup_lr=1e-6`, `weight_decay=0.05`, P3
length penalty, `beta=0.04`, and `epsilon=0.2`. The single-GPU run uses
physical GPU 3 and samples four completions per update. For 1,000 rows, this gives
1,000 updates per epoch on one GPU. The run uses 20,000 updates (20 passes) and
250 warmup updates, shortening the released 60,000-step schedule while limiting
repeated optimization on the small dataset. The
scheduler then holds the configured minimum `1e-5`. Checkpoints are written
every 1,000 global steps and to `checkpoint-final`.

Run from the project directory:

```bash
bash qwen_SFT/run_grpo.sh
```

Run on GPUs 2 and 3 by default:

```bash
bash qwen_SFT/run_grpo.sh
```

For a one-step smoke test, use `--limit 2 --max_steps 1`. The official wheel
metric is loaded lazily so importing the trainer does not require vLLM.
