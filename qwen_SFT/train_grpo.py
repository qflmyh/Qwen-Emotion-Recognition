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

from affect_reward import reward_batch

MODEL = "/mnt/guest/model/Qwen2.5-Omni-3B"
SFT_ADAPTER = "/mnt/guest/project/qwen_demo/qwen_SFT/output/sft_20261019_gpu2_3_sdpa_cached/checkpoint-final"
DATA_ROOT = "/mnt/share/dataset/MER2025/mer2025"
RL_LABELS = "/mnt/guest/source_code/AffectGPT-master/AffectGPT-master/AffectGPT-RL/dataset/mer2025ov1000-emotion.csv"
OUTPUT = "/mnt/guest/project/qwen_demo/qwen_SFT/grpo_output"
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text and speech.")
QUESTION = ("Please recognize all possible emotional states of the character using the "
            "facial expressions, body movements, tone, subtitle content, and other "
            "audiovisual cues. Output only the final open-vocabulary emotion labels in "
            "exactly this format: <answer>label1, label2, ...</answer>. Do not include "
            "reasoning or any other text.")


class MER2025OV:
    """The 1,000 MER2025-OV examples used by AffectGPT-RL (not Track 3 reasons)."""
    def __init__(self, root, annotation_file, limit=0):
        root = Path(root)
        requested = Path(annotation_file) if annotation_file else None
        candidates = [
            requested,
            root / "mer2025ov1000-emotion.csv",
            root / "track2_train_mer2025ov1000.csv",
            Path(RL_LABELS),
        ]
        annotation_file = next((path for path in candidates if path and path.is_file()), None)
        if annotation_file is None:
            raise FileNotFoundError("No MER2025-OV label CSV found. Checked: "
                                    + ", ".join(str(path) for path in candidates if path))
        subtitles = {}
        subtitle_file = root / "subtitle_chieng.csv"
        if subtitle_file.exists():
            with subtitle_file.open(encoding="utf-8", newline="") as handle:
                subtitles = {r["name"]: (r.get("english") or "").strip()
                             for r in csv.DictReader(handle)}
        self.rows = []
        with annotation_file.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                name = row["name"]
                labels = next((str(row.get(key) or "").strip()
                               for key in ("openset", "label", "emotion", "emotions")
                               if row.get(key)), "")
                audio = root / "audio" / f"{name}.wav"
                frames = root / "video" / "sample8frame" / f"{name}.npz"
                video = root / "video" / f"{name}.mp4"
                if audio.is_file() and (video.is_file() or frames.is_file()) and labels:
                    self.rows.append({
                        "name": name, "labels": labels, "frames": frames,
                        "video": video, "subtitle": subtitles.get(name, ""), "audio": audio,
                    })
                    if limit and len(self.rows) >= limit:
                        break
        if not self.rows:
            raise ValueError(f"No usable MER2025-OV rows found in {annotation_file}; "
                             "expected columns name,openset and matching audio/video files")
        print(f"Loaded MER2025-OV rows={len(self.rows)} labels={annotation_file}", flush=True)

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
    parser.add_argument("--annotation_file", default="",
                        help="AffectGPT-RL MER2025-OV label CSV (columns: name,openset)")
    parser.add_argument("--output_dir", default=OUTPUT)
    parser.add_argument("--attn_impl", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--max_steps", type=int, default=10000,
                        help="20 epochs x 500 synchronized updates/epoch on two ranks")
    parser.add_argument("--steps_per_epoch", type=int, default=500,
                        help="Global updates per epoch; 1,000 rows / 2 ranks = 500")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--warmup_steps", type=int, default=250)
    parser.add_argument("--warmup_lr", type=float, default=1e-6)
    parser.add_argument("--min_learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--length_penalty", choices=["p3", "none"], default="p3")
    parser.add_argument("--format_weight", type=float, default=0.0,
                        help="AffectGPT-RL formatbeta; released configuration sets 0")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=0, help="Use first N samples for smoke tests")
    parser.add_argument("--seed", type=int, default=42)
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

    dataset = MER2025OV(args.data_root, args.annotation_file, args.limit)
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
        reward_items = reward_batch(completions, row["labels"],
                                    length_penalty=args.length_penalty == "p3",
                                    format_weight=args.format_weight)
        rewards = torch.tensor([item[0] for item in reward_items], device=device, dtype=torch.float32)
        accuracy_rewards = torch.tensor([item[1] for item in reward_items], device=device, dtype=torch.float32)
        format_rewards = torch.tensor([item[2] for item in reward_items], device=device, dtype=torch.float32)
        advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=True) + 1e-4)

        thinker.train()
        optimizer.zero_grad(set_to_none=True)
        current = token_log_probs(train_thinker, generated, prompt_length, inputs, mask)
        # Released AffectGPT-RL uses a reference-free REINFORCE/GRPO surrogate:
        # no old-policy clipping and no KL term (beta=0).
        per_token_surrogate = torch.exp(current - current.detach()) * advantages.unsqueeze(1)
        per_sample_loss = -(per_token_surrogate * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        loss = per_sample_loss.mean()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        optimizer.step()
        scheduler.step()

        if rank == 0 and step % args.log_steps == 0:
            print(f"step={step}/{args.max_steps} loss={loss.item():.4f} "
                  f"reward={rewards.mean().item():.3f} ew_f1={accuracy_rewards.mean().item():.3f} "
                  f"format={format_rewards.mean().item():.3f} reward_std={rewards.std(unbiased=False).item():.3f} "
                  f"lr={scheduler.get_last_lr()[0]:.2e} grad_norm={float(grad_norm):.3f} "
                  f"name={row['name']}", flush=True)
            if step <= 3:
                print("completions=" + repr(completions), flush=True)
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
