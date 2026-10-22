# MER2025-OV multimodal GRPO

`train_grpo.py` implements the released AffectGPT-RL Stage 2 objective for the
Qwen2.5-Omni 3B model. It starts from the final SFT adapter at
`qwen_SFT/output/sft_20261019_gpu2_3_sdpa_cached/checkpoint-final` and keeps the
SFT audio/video emotion adapters trainable together with the Thinker LoRA.
The audio tower and visual tower remain frozen.

The dataset is MER2025-OV: a CSV with `name,openset` labels, paired with the
audio WAV and either the cached eight-frame NPZ or the original MP4 under
`/mnt/share/dataset/MER2025/mer2025`. The loader first checks a local
`mer2025ov1000-emotion.csv`/`track2_train_mer2025ov1000.csv`, then uses the
released CSV under `AffectGPT-RL/dataset/`.

For every prompt, four completions are sampled. The reward is the official
emotion-wheel level-1 macro F1 averaged over the five wheels. A malformed
answer receives zero accuracy reward. GRPO prompts request only
`<answer>label1, label2, ...</answer>`; reasoning text is omitted because the
active reward scores only the final emotion labels. The released P3 length penalty is
applied when the predicted label count is larger than the gold count:

`EW_F1 * log(number of gold labels) / log(number of predicted labels)`.

The default `format_weight=0` matches `formatbeta=0` in the released config;
answer-only format correctness is logged but does not change the reward. The group rewards
are standardized to advantages and optimized with the reference-free surrogate
`-mean(exp(logp - stop_gradient(logp)) * advantage)` over completion tokens.
There is no reference model, KL term, PPO old-policy clipping, or separate
ROUGE/reason reward. This is the same simplified objective used by the
released `affectgpt_r1_noref_ovlabel4` implementation.

The 3B project configuration retains the core released settings where they
remain useful: `num_generations=4`, `max_new_tokens=96` for answer-only
completions, `learning_rate=1e-5`, `warmup_lr=1e-6`, `weight_decay=0.05`, P3
length penalty, and `format_weight=0`. It uses synchronous data parallelism on
physical GPUs 2 and 3. Each rank processes one distinct sample and samples four
completions; gradients are synchronized before each optimizer update. For
1,000 rows, this gives 500 global updates per epoch. The run uses 10,000 global
updates (20 passes) and 250 warmup updates, shortening the released 60,000-step
schedule while limiting repeated optimization on the small dataset. The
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
