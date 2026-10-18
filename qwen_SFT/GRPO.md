# MER2025 Track 3 Multimodal GRPO

`train_grpo.py` starts from `/mnt/guest/model/Qwen2.5-Omni-3B` with
`/mnt/guest/model/sft-qwen-mer2025` as the trainable policy adapter. Each prompt
contains the English subtitle, audio WAV, and the pre-sampled eight RGB frames
from `video/sample8frame/<name>.npz`.

The selected annotation file is
`/mnt/share/dataset/MER2025/mer2025/track3_train_mercaptionplus.csv`. Its
`reason` field is free-form explanatory text, not the manually annotated
MER2025-OV emotion labels used for RL in AffectGPT-R1. Therefore this run is a
proxy-reward experiment, not a reproduction of the paper's Accuracy reward.
Reward is ROUGE-L F1 between generated text (the content inside `<answer>` when
present, otherwise the full completion) and the reference reason, plus small
bonuses for opening and closing answer tags. This may favor lexical imitation
of the reference explanations and should not be interpreted as emotion-label
accuracy.

For each prompt the script samples a group (default 4), normalizes rewards
within that group, and takes one clipped policy-gradient update. The default
learning rate is `1e-5`; KL is disabled by default, consistent with the paper's
final simplified objective. A positive `--beta` enables an optional SFT-adapter
KL penalty. LoRA dropout is disabled to keep generation and update policies
aligned.

Run from the project directory:

```bash
bash qwen_SFT/run_grpo.sh --max_steps 1000 --num_generations 4
```

GPU 3 is selected by default and can be overridden with `CUDA_VISIBLE_DEVICES`.
Checkpoints are saved every 100 steps under `qwen_SFT/grpo_output/`; the final
adapter is written to `checkpoint-final/`. Use `--limit 2 --max_steps 1` for a
small smoke run. The MER2025 dataset is subject to its local EULA and
non-commercial research restrictions; data and generated checkpoints are not
tracked by Git.
