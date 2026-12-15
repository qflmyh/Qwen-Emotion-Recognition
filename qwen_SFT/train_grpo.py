#!/usr/bin/env python
"""AffectGPT-R1 style emotion-wheel GRPO for Qwen2.5-Omni."""
import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from PIL import Image

from affect_reward import extract_answer, extract_modality_cues, extract_reflection_answer, reward_batch

MODEL = "/mnt/guest/model/Qwen2.5-Omni-3B"
SFT_ADAPTER = "/mnt/guest/project/qwen_demo/qwen_SFT/output/sft_20261019_gpu2_3_sdpa_cached/checkpoint-final"
DATA_ROOT = "/mnt/share/dataset/MER2025/mer2025"
CLUE_AUDIT = "/mnt/guest/dataset/mer2025_rewrite_clue/track3_train_mercaptionplus_rewrite_filtered.audit.csv"
EMOTION_LABELS = "/mnt/guest/source_code/AffectGPT-master/AffectGPT-master/AffectGPT-RL/dataset/mercaptionplus-emotion.csv"
OUTPUT = "/mnt/guest/project/qwen_demo/qwen_SFT/grpo_output_qwen_grpo_emo"
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text and speech.")
QUESTION = ("Please recognize all possible emotional states of the character using the facial expressions, "
            "body movements, tone, subtitle content, and other audiovisual cues. Return exactly this "
            "structure: <think>briefly explain the relevant visual and vocal evidence and how the "
            "audiovisual cues support the emotion</think><answer>label1, label2, ...</answer>. "
            "Keep the reasoning concise and do not invent cues that are not present.")
REFLECTION_QUESTION = ("Infer the character's emotional state using only the following audio and video reasoning clues. "
                       "Treat both modalities together. Output only open-vocabulary emotion labels in "
                       "this format: <answer>label1, label2, ...</answer>.")


class MER2025OV:
    """Random 1,000 paired-cue MER-Caption+ samples with emotion labels."""
    def __init__(self, root, annotation_file, label_file, sample_size=1000, seed=42, limit=0):
        root = Path(root)
        annotation_file, label_file = Path(annotation_file), Path(label_file)
        if not annotation_file.is_file():
            raise FileNotFoundError(f"Cue audit CSV not found: {annotation_file}")
        if not label_file.is_file():
            raise FileNotFoundError(f"Emotion label CSV not found: {label_file}")
        with label_file.open(encoding="utf-8-sig", newline="") as handle:
            labels_by_name = {r["name"]: (r.get("openset") or "").strip()
                              for r in csv.DictReader(handle)}
        subtitles = {}
        subtitle_file = root / "subtitle_chieng.csv"
        if subtitle_file.exists():
            with subtitle_file.open(encoding="utf-8-sig", newline="") as handle:
                subtitles = {r["name"]: (r.get("english") or "").strip()
                             for r in csv.DictReader(handle)}
        candidates = []
        with annotation_file.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                name = row["name"]
                visual_cues = (row.get("filtered_visual_cues") or "").strip()
                audio_cues = (row.get("filtered_audio_cues") or "").strip()
                labels = labels_by_name.get(name, "")
                audio = root / "audio" / f"{name}.wav"
                frames = root / "video" / "sample8frame" / f"{name}.npz"
                video = root / "video" / f"{name}.mp4"
                if (visual_cues and audio_cues and labels and audio.is_file()
                        and (video.is_file() or frames.is_file())):
                    candidates.append({
                        "name": name, "labels": labels, "frames": frames,
                        "video": video, "subtitle": subtitles.get(name, ""), "audio": audio,
                        "visual_cues": visual_cues, "audio_cues": audio_cues,
                    })
        if sample_size <= 0:
            raise ValueError("sample_size must be positive")
        if len(candidates) < sample_size:
            raise ValueError(f"Need {sample_size} paired-cue rows, found {len(candidates)}")
        self.rows = random.Random(seed).sample(candidates, sample_size)
        if limit:
            self.rows = self.rows[:limit]
        print(f"Loaded paired-cue rows={len(self.rows)} from {len(candidates)} eligible; "
              f"labels={label_file}, clues={annotation_file}, seed={seed}", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index].copy()
        if row["frames"].is_file():
            with np.load(row["frames"]) as sample:
                frames = sample["frames"]
            if frames.shape != (3, 8, 224, 224):
                raise ValueError(f"Expected 8 RGB frames in {row['frames']}, got {frames.shape}")
            row["video_frames"] = [Image.fromarray(frame.transpose(1, 2, 0))
                                   for frame in frames.transpose(1, 0, 2, 3)]
        else:
            import decord
            reader = decord.VideoReader(uri=str(row["video"]))
            count = min(8, len(reader))
            indices = np.arange(0, len(reader), len(reader) / count).astype(int).tolist()
            indices.extend([indices[-1]] * (8 - len(indices)))
            row["video_frames"] = [Image.fromarray(frame) for frame in reader.get_batch(indices).asnumpy()]
        row["audio"] = str(row["audio"])
        row["video"] = str(row["video"])
        return row

    def write_manifest(self, path):
        fields = ["name", "labels", "visual_cues", "audio_cues"]
        with Path(path).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row[key] for key in fields} for row in self.rows)


def repeat_batch(inputs, count):
    return {key: value.repeat_interleave(count, dim=0) if torch.is_tensor(value) else value
            for key, value in inputs.items()}


def completion_mask(completion_ids, tokenizer):
    mask = torch.ones_like(completion_ids, dtype=torch.bool)
    if tokenizer.pad_token_id is not None:
        mask &= completion_ids.ne(tokenizer.pad_token_id)
    eos = tokenizer.eos_token_id
    if eos is not None:
        eos_mask = completion_ids.eq(eos)
        after_eos = eos_mask.cumsum(dim=1) - eos_mask.long()
        mask &= after_eos.eq(0)
    return mask


def token_log_probs(model, sequences, prompt_length, inputs, mask):
    model_inputs = repeat_batch(inputs, sequences.shape[0])
    model_inputs["input_ids"] = sequences
    model_inputs["attention_mask"] = torch.cat(
        [model_inputs["attention_mask"], mask.long()], dim=1)
    outputs = model(**model_inputs, use_cache=False, return_dict=True)
    logits = outputs.logits[:, prompt_length - 1:-1].float()
    targets = sequences[:, prompt_length:]
    return logits.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--sft_adapter", default=SFT_ADAPTER)
    parser.add_argument("--data_root", default=DATA_ROOT)
    parser.add_argument("--annotation_file", default=CLUE_AUDIT,
                        help="Filtered clue audit CSV with paired audio/video cues")
    parser.add_argument("--label_file", default=EMOTION_LABELS,
                        help="MER-Caption+ emotion labels CSV (name,openset)")
    parser.add_argument("--output_dir", default=OUTPUT)
    parser.add_argument("--attn_impl", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_steps", type=int, default=10000,
                        help="20 epochs x 500 synchronized updates/epoch on two ranks")
    parser.add_argument("--steps_per_epoch", type=int, default=500,
                        help="Global synchronized updates per epoch; 1,000 rows / 2 ranks")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--warmup_steps", type=int, default=250)
    parser.add_argument("--warmup_lr", type=float, default=1e-6)
    parser.add_argument("--min_learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--length_penalty", choices=["p3", "none"], default="p3")
    parser.add_argument("--reflection_weight", type=float, default=0.5,
                        help="Weight for combined audio/video reflection Emotion Wheel F1")
    parser.add_argument("--consistency_weight", type=float, default=0.2,
                        help="Weight for answer/reflection emotion-wheel consistency F1")
    parser.add_argument("--reflection_max_new_tokens", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.04,
                        help="KL coefficient against the frozen SFT reference adapter")
    parser.add_argument("--epsilon", type=float, default=0.2,
                        help="PPO/GRPO probability-ratio clipping range")
    parser.add_argument("--format_weight", type=float, default=0.0,
                        help="AffectGPT-RL formatbeta; released configuration sets 0")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=0, help="Use first N samples for smoke tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample_size", type=int, default=1000)
    parser.add_argument("--resume_from_checkpoint", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_generations < 2:
        raise ValueError("GRPO requires at least two generations per prompt")
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed GRPO requires CUDA on every rank")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    random.seed(args.seed)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    from peft import PeftModel
    from qwen_omni_utils import process_audio_info, process_vision_info
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    from train_lora import (adapter_owner, install_emotion_adapters,
                            load_emotion_adapters, save_emotion_adapters)

    dataset = MER2025OV(args.data_root, args.annotation_file, args.label_file,
                        sample_size=args.sample_size, seed=args.seed, limit=args.limit)
    if distributed and len(dataset) % world_size != 0:
        raise ValueError(f"Dataset size {len(dataset)} must divide evenly across {world_size} ranks")
    local_rows = len(dataset) // world_size
    if args.steps_per_epoch > local_rows:
        raise ValueError(f"steps_per_epoch={args.steps_per_epoch} exceeds rows per rank={local_rows}")
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation=args.attn_impl)
    model.to(device)
    model.disable_talker()
    install_emotion_adapters(model.thinker, device, torch.bfloat16)
    load_emotion_adapters(model.thinker, args.resume_from_checkpoint or args.sft_adapter)
    thinker = PeftModel.from_pretrained(
        model.thinker, args.resume_from_checkpoint or args.sft_adapter, is_trainable=True)
    thinker.set_adapter("default")
    # Keep a frozen copy of the original SFT adapter as the KL reference.
    # It shares the same base model, avoiding a second 3B backbone in memory.
    if args.beta > 0:
        thinker.load_adapter(args.sft_adapter, adapter_name="reference", is_trainable=False)
        thinker.set_adapter("default")
    for config in thinker.peft_config.values():
        config.base_model_name_or_path = args.model
    model.thinker = thinker
    for name, module in thinker.named_modules():
        if ".lora_dropout." in name and isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    owner = adapter_owner(thinker)
    for parameter in owner.audio_emotion_adapter.parameters():
        parameter.requires_grad = True
    for parameter in owner.video_emotion_adapter.parameters():
        parameter.requires_grad = True
    for module_name in ("visual", "audio_tower"):
        module = getattr(owner, module_name, None)
        if module is not None:
            for parameter in module.parameters():
                parameter.requires_grad = False
    thinker.config.use_cache = False
    thinker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(thinker, "enable_input_require_grads"):
        thinker.enable_input_require_grads()
    train_thinker = (DistributedDataParallel(
        thinker, device_ids=[local_rank], output_device=local_rank,
        broadcast_buffers=False, find_unused_parameters=False)
        if distributed else thinker)
    trainable = [parameter for parameter in thinker.parameters() if parameter.requires_grad]
    # Keep the optimizer's base LR aligned with the scheduler denominator.
    # LambdaLR applies a multiplier, so initializing AdamW at warmup_lr here
    # would scale the intended schedule down by another warmup_lr/learning_rate.
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (args.warmup_lr + (args.learning_rate - args.warmup_lr)
                      * min(step / max(args.warmup_steps, 1), 1)) / args.learning_rate
        if step < args.warmup_steps else args.min_learning_rate / args.learning_rate)
    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        dataset.write_manifest(output_dir / "selected_samples.csv")
    if distributed:
        dist.barrier()
    tokenizer = processor.tokenizer
    for step in range(1, args.max_steps + 1):
        within_epoch = (step - 1) % args.steps_per_epoch
        if within_epoch == 0:
            global_order = list(range(len(dataset)))
            random.Random(args.seed + (step - 1) // args.steps_per_epoch).shuffle(global_order)
            sample_order = global_order[rank::world_size]
        row = dataset[sample_order[within_epoch]]
        user_text = f"<subtitle>{row['subtitle']}</subtitle>. {QUESTION}"
        conversation = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                        {"role": "user", "content": [
                            {"type": "audio", "audio": row["audio"]},
                            {"type": "video", "video": row["video_frames"], "sample_fps": 1.0},
                            {"type": "text", "text": user_text}]}]
        prompt = processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True)
        audios = process_audio_info([conversation], use_audio_in_video=False)
        images, videos = process_vision_info([conversation])
        inputs = processor(text=[prompt], audio=audios, images=images, videos=videos,
                           return_tensors="pt", padding=True, use_audio_in_video=False)
        inputs = {key: value.to(
            device=device, dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
                  if torch.is_tensor(value) else value for key, value in inputs.items()}

        thinker.eval()
        with torch.no_grad():
            generated = model.generate(
                **inputs, return_audio=False, thinker_max_new_tokens=args.max_new_tokens,
                thinker_do_sample=True, thinker_num_return_sequences=args.num_generations,
                thinker_temperature=args.temperature, thinker_top_p=args.top_p,
                thinker_pad_token_id=tokenizer.pad_token_id)
        prompt_length = inputs["input_ids"].shape[1]
        completion_ids = generated[:, prompt_length:]
        mask = completion_mask(completion_ids, tokenizer)
        completions = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)

        # Reflect once on the complete, unsegmented think text. This is reward inference
        # only; its generated tokens do not belong to the policy-gradient loss.
        reflection_inputs = []
        has_reflection_cues = []
        for completion in completions:
            cues = extract_modality_cues(completion)
            reflection_inputs.append(cues or "No reasoning clues were provided.")
            has_reflection_cues.append(bool(cues))
        reflection_prompts = [
            f"{REFLECTION_QUESTION}\n{cues}\n<answer>"
            for cues in reflection_inputs
        ]
        reflection_tokens = tokenizer(
            reflection_prompts, return_tensors="pt", padding=True, add_special_tokens=True)
        reflection_tokens = {key: value.to(device) for key, value in reflection_tokens.items()}
        thinker.eval()
        with torch.no_grad():
            reflection_generated = model.generate(
                **reflection_tokens, return_audio=False, thinker_do_sample=False,
                thinker_max_new_tokens=args.reflection_max_new_tokens,
                thinker_pad_token_id=tokenizer.pad_token_id)
        reflection_texts = tokenizer.batch_decode(
            reflection_generated[:, reflection_tokens["input_ids"].shape[1]:],
            skip_special_tokens=True)
        reflection_labels = [
            extract_reflection_answer(text) if has_cues else ""
            for text, has_cues in zip(reflection_texts, has_reflection_cues)
        ]
        reward_items = reward_batch(
            completions, row["labels"], reflection_labels=reflection_labels,
            length_penalty=args.length_penalty == "p3",
            reflection_weight=args.reflection_weight,
            consistency_weight=args.consistency_weight)
        rewards = torch.tensor([item[0] for item in reward_items], device=device, dtype=torch.float32)
        accuracy_rewards = torch.tensor([item[1] for item in reward_items], device=device, dtype=torch.float32)
        reflection_rewards = torch.tensor([item[2] for item in reward_items], device=device, dtype=torch.float32)
        consistency_rewards = torch.tensor([item[3] for item in reward_items], device=device, dtype=torch.float32)
        advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=True) + 1e-4)

        # Record token log probabilities under the rollout policy and the fixed
        # SFT reference before updating the trainable adapter.
        thinker.eval()
        with torch.no_grad():
            old_log_probs = token_log_probs(
                train_thinker, generated, prompt_length, inputs, mask).detach()
            reference_log_probs = None
            if args.beta > 0:
                thinker.set_adapter("reference")
                reference_log_probs = token_log_probs(
                    train_thinker, generated, prompt_length, inputs, mask).detach()
                thinker.set_adapter("default")

        thinker.train()
        optimizer.zero_grad(set_to_none=True)
        current = token_log_probs(train_thinker, generated, prompt_length, inputs, mask)
        log_ratio = (current - old_log_probs).clamp(-20, 20)
        ratio = log_ratio.exp()
        clipped_ratio = ratio.clamp(1.0 - args.epsilon, 1.0 + args.epsilon)
        policy_objective = torch.minimum(
            ratio * advantages.unsqueeze(1),
            clipped_ratio * advantages.unsqueeze(1))

        # Nonnegative sampled KL estimate against the frozen SFT reference.
        if reference_log_probs is not None:
            log_ref_ratio = (reference_log_probs - current).clamp(-20, 20)
            kl = log_ref_ratio.exp() - log_ref_ratio - 1.0
            half_steps = max(args.max_steps / 2.0, 1.0)
            effective_beta = (args.beta * 0.25 if step > half_steps else
                              args.beta * (1.0 - 0.75 * step / half_steps))
        else:
            kl = torch.zeros_like(current)
            effective_beta = 0.0
        token_objective = policy_objective - effective_beta * kl
        per_sample_loss = -(token_objective * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        loss = per_sample_loss.mean()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        optimizer.step()
        scheduler.step()

        if rank == 0 and step % args.log_steps == 0:
            print(f"step={step}/{args.max_steps} loss={loss.item():.4f} "
                  f"reward={rewards.mean().item():.3f} ew_f1={accuracy_rewards.mean().item():.3f} "
                  f"reflection_ew_f1={reflection_rewards.mean().item():.3f} "
                  f"consistency_ew_f1={consistency_rewards.mean().item():.3f} "
                  f"reflection_weight={args.reflection_weight:.3f} "
                  f"consistency_weight={args.consistency_weight:.3f} "
                  f"reward_std={rewards.std(unbiased=False).item():.3f} "
                  f"kl={(kl * mask).sum().item() / mask.sum().clamp_min(1).item():.4f} "
                  f"beta={effective_beta:.4f} clipfrac={(((ratio - clipped_ratio).abs() > 1e-6) * mask).sum().item() / mask.sum().clamp_min(1).item():.4f} "
                  f"lr={scheduler.get_last_lr()[0]:.2e} grad_norm={float(grad_norm):.3f} "
                  f"name={row['name']}", flush=True)
            if step <= 3:
                print("completions=" + repr(completions), flush=True)
                print("reflection=" + repr(reflection_texts), flush=True)
        if rank == 0 and args.save_steps > 0 and step % args.save_steps == 0:
            checkpoint = output_dir / f"checkpoint-{step}"
            thinker.save_pretrained(checkpoint, selected_adapters=["default"])
            save_emotion_adapters(thinker, checkpoint)
            processor.save_pretrained(checkpoint)
        if distributed and args.save_steps > 0 and step % args.save_steps == 0:
            dist.barrier()

    if rank == 0:
        checkpoint = output_dir / "checkpoint-final"
        thinker.save_pretrained(checkpoint, selected_adapters=["default"])
        save_emotion_adapters(thinker, checkpoint)
        processor.save_pretrained(checkpoint)
        print(f"Training complete: {checkpoint}", flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
