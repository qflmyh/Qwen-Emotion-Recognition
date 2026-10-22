#!/usr/bin/env python
"""AffectGPT-R1 style cold-start LoRA SFT for Qwen2.5-Omni.

The trainer consumes MER-Caption+ videos, keeps Qwen-Omni's native video/audio
pipeline, and trains only the Thinker LoRA weights plus small modality adapters.
The assistant target is supervised after the multimodal prompt boundary only.
"""
import argparse
import json
import os
import random
import re
import shutil
import time
import types
from pathlib import Path

os.environ.setdefault("USE_AUDIO_IN_VIDEO", "1")
os.environ.setdefault("MAX_PIXELS", "200704")
os.environ.setdefault("VIDEO_MAX_PIXELS", "200704")
os.environ.setdefault("FPS_MAX_FRAMES", "8")

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text and speech.")
DEFAULT_MODEL = "/mnt/guest/model/Qwen2.5-Omni-3B"
DEFAULT_DATA = "/mnt/guest/project/qwen_demo/qwen_SFT/data/mer2025_train_hybrid.jsonl"
DEFAULT_OUTPUT = "/mnt/guest/project/qwen_demo/qwen_SFT/output"


class EmotionAdapter(torch.nn.Module):
    """Zero-initialized residual adapter for one continuous modality stream."""
    def __init__(self, hidden_size, bottleneck=256, scale=0.1):
        super().__init__()
        self.norm = torch.nn.LayerNorm(hidden_size)
        self.down = torch.nn.Linear(hidden_size, bottleneck, bias=False)
        self.act = torch.nn.SiLU()
        self.up = torch.nn.Linear(bottleneck, hidden_size, bias=False)
        self.scale = scale
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.scale * self.up(self.act(self.down(self.norm(x))))


def install_emotion_adapters(thinker, device, dtype):
    hidden = int(thinker.config.text_config.hidden_size)
    thinker.audio_emotion_adapter = EmotionAdapter(hidden).to(device=device, dtype=dtype)
    thinker.video_emotion_adapter = EmotionAdapter(hidden).to(device=device, dtype=dtype)
    original_audio = thinker.get_audio_features
    original_video = thinker.get_video_features

    def audio_with_adapter(self, *args, **kwargs):
        return self.audio_emotion_adapter(original_audio(*args, **kwargs))

    def video_with_adapter(self, *args, **kwargs):
        return self.video_emotion_adapter(original_video(*args, **kwargs))

    thinker.get_audio_features = types.MethodType(audio_with_adapter, thinker)
    thinker.get_video_features = types.MethodType(video_with_adapter, thinker)


def adapter_owner(thinker):
    if hasattr(thinker, "module"):
        thinker = thinker.module
    if hasattr(thinker, "get_base_model"):
        thinker = thinker.get_base_model()
    return thinker


def save_emotion_adapters(thinker, path):
    owner = adapter_owner(thinker)
    torch.save({
        "audio": owner.audio_emotion_adapter.state_dict(),
        "video": owner.video_emotion_adapter.state_dict(),
    }, Path(path) / "emotion_adapters.pt")


def load_emotion_adapters(thinker, path):
    state_file = Path(path) / "emotion_adapters.pt"
    if not state_file.exists():
        legacy = Path(path) / "audio_emotion_adapter.pt"
        if not legacy.exists():
            return
        state = {"audio": torch.load(legacy, map_location="cpu", weights_only=True)}
    else:
        state = torch.load(state_file, map_location="cpu", weights_only=True)
    owner = adapter_owner(thinker)
    if "audio" in state:
        owner.audio_emotion_adapter.load_state_dict(state["audio"])
    if "video" in state:
        owner.video_emotion_adapter.load_state_dict(state["video"])


class MERCaptionPlus(Dataset):
    def __init__(self, paths):
        self.rows = []
        for path in paths:
            with Path(path).open(encoding="utf-8") as handle:
                self.rows.extend(json.loads(line) for line in handle if line.strip())
        if not self.rows:
            raise ValueError("The training dataset is empty.")
        for row in self.rows:
            if row.get("videos"):
                row["video"] = row["videos"][0]
            elif row.get("video"):
                pass
            else:
                raise ValueError("Each sample must provide a video path for multimodal SFT.")
            messages = row.get("messages", [])
            assistant = next((m.get("content", "") for m in messages
                              if m.get("role") == "assistant"), "")
            user = next((m.get("content", "") for m in messages
                         if m.get("role") == "user"), "")
            row["user"] = user
            row["answer"] = assistant
            video_path = Path(row["video"])
            name = row.get("name") or video_path.stem
            dataset_root = video_path.parent.parent
            row["audio"] = str(dataset_root / "audio" / f"{name}.wav")
            row["frames"] = str(video_path.parent / "sample8frame" / f"{name}.npz")
            for media_path in (Path(row["audio"]), Path(row["frames"])):
                if not media_path.exists():
                    raise FileNotFoundError(f"Pre-extracted modality file does not exist: {media_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(row["frames"]) as sample:
            frames = sample["frames"]
        if frames.shape != (3, 8, 224, 224):
            raise ValueError(f"Expected cached frames with shape (3, 8, 224, 224), got {frames.shape}")
        video_frames = [Image.fromarray(frame.transpose(1, 2, 0))
                        for frame in frames.transpose(1, 0, 2, 3)]
        return {"video_frames": video_frames, "audio": row["audio"],
                "user": row["user"], "answer": row["answer"]}


def sampled_frames(path, nframes=8):
    """Use AffectGPT's chronological decord sampling rule."""
    import decord
    reader = decord.VideoReader(uri=path)
    length = len(reader)
    if length <= 0:
        raise RuntimeError(f"Empty video: {path}")
    count = min(nframes, length)
    indices = np.arange(0, length, length / count).astype(int).tolist()
    indices.extend([indices[-1]] * (nframes - len(indices)))
    return [Image.fromarray(frame) for frame in reader.get_batch(indices).asnumpy()]


def make_conversation(row, assistant=False):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [
            {"type": "video", "video": row["video_frames"], "nframes": 8},
            {"type": "audio", "audio": row["audio"]},
            {"type": "text", "text": row["user"]},
        ]},
    ]
    if assistant:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": row["answer"]}]})
    return messages


def collate(rows, processor):
    from qwen_omni_utils import process_audio_info, process_vision_info

    conversations = [make_conversation(row) for row in rows]
    complete = [make_conversation(row, assistant=True) for row in rows]
    text = [processor.apply_chat_template(item, add_generation_prompt=False, tokenize=False)
            for item in complete]

    # Reuse MER2025's pre-extracted wav and uniformly sampled 8-frame cache.
    audios = process_audio_info(conversations, use_audio_in_video=False)
    images, videos = process_vision_info(conversations)
    inputs = processor(text=text, audio=audios, images=images, videos=videos,
                       return_tensors="pt", padding=True, use_audio_in_video=False)

    labels = torch.full_like(inputs["input_ids"], -100)
    marker = processor.tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    for index, token_ids in enumerate(inputs["input_ids"]):
        ids = token_ids.tolist()
        starts = [i + len(marker) for i in range(len(ids) - len(marker) + 1)
                  if ids[i:i + len(marker)] == marker]
        if not starts:
            raise RuntimeError("Could not locate the assistant response boundary.")
        labels[index, starts[-1]:] = inputs["input_ids"][index, starts[-1]:]
    if "attention_mask" in inputs:
        labels.masked_fill_(inputs["attention_mask"] == 0, -100)
    inputs["labels"] = labels
    return inputs


def move_inputs(inputs, device, dtype=torch.bfloat16, non_blocking=False):
    if device is None:
        return inputs
    for key, value in list(inputs.items()):
        if torch.is_tensor(value):
            target_dtype = dtype if value.is_floating_point() else value.dtype
            inputs[key] = value.to(device=device, dtype=target_dtype, non_blocking=non_blocking)
    return inputs


def record_stream(value, stream):
    if torch.is_tensor(value):
        value.record_stream(stream)
    elif isinstance(value, dict):
        for item in value.values():
            record_stream(item, stream)
    elif isinstance(value, (list, tuple)):
        for item in value:
            record_stream(item, stream)


class CudaPrefetchLoader:
    def __init__(self, loader, device, dtype):
        self.loader = loader
        self.device = device
        self.dtype = dtype
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        if self.stream is None:
            for batch in self.loader:
                yield move_inputs(batch, self.device, self.dtype)
            return
        iterator = iter(self.loader)
        self._preload(iterator)
        batch = self._next(iterator)
        while batch is not None:
            yield batch
            batch = self._next(iterator)

    def _preload(self, iterator):
        try:
            batch = next(iterator)
        except StopIteration:
            self.batch = None
            return
        with torch.cuda.stream(self.stream):
            self.batch = move_inputs(batch, self.device, self.dtype, non_blocking=True)

    def _next(self, iterator):
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        batch = self.batch
        if batch is not None:
            record_stream(batch, torch.cuda.current_stream(self.device))
        self._preload(iterator)
        return batch


class GlobalBatchSampler(Sampler):
    """Partition each global batch across ranks without changing its size."""
    def __init__(self, dataset_size, global_batch_size, rank=0, world_size=1, seed=42):
        if world_size > global_batch_size:
            raise ValueError("world_size cannot exceed global batch size")
        self.dataset_size = dataset_size
        self.global_batch_size = global_batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.dataset_size // self.global_batch_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.dataset_size, generator=generator).tolist()
        full_size = len(self) * self.global_batch_size
        for offset in range(0, full_size, self.global_batch_size):
            batch = indices[offset:offset + self.global_batch_size]
            base = self.global_batch_size // self.world_size
            remainder = self.global_batch_size % self.world_size
            begin = self.rank * base + min(self.rank, remainder)
            end = begin + base + int(self.rank < remainder)
            yield batch[begin:end]


def set_learning_rate(optimizer, global_step, total_steps, warmup_steps,
                      warmup_lr, init_lr, min_lr):
    """Match AffectGPT's linear-warmup/cosine schedule and configured values."""
    if global_step < warmup_steps:
        lr = warmup_lr + (init_lr - warmup_lr) * global_step / max(warmup_steps, 1)
    else:
        progress = min(1.0, global_step / max(total_steps, 1))
        lr = (init_lr - min_lr) * 0.5 * (1.0 + np.cos(np.pi * progress)) + min_lr
    for group in optimizer.param_groups:
        group["lr"] = float(lr)
    return float(lr)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default=DEFAULT_DATA, help="Comma-separated JSONL files")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    # Match the reference AffectGPT training script.
    parser.add_argument("--attn_impl", choices=["sdpa", "eager", "flash_attention_2"],
                        default="flash_attention_2")
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=float, default=None)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    # Match the reference script's per-device batch, accumulation and schedule.
    parser.add_argument("--num_train_epochs", type=int, default=60)
    parser.add_argument("--iters_per_epoch", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=-1, help="Optional smoke-test limit")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--min_learning_rate", type=float, default=1e-5)
    parser.add_argument("--warmup_learning_rate", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=5000)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from_checkpoint", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        rank, world_size = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0
    if world_size > args.batch_size:
        raise ValueError("world size must be <= global batch size to preserve batch semantics")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    paths = [path for path in args.dataset.split(",") if path]
    dataset = MERCaptionPlus(paths)

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    use_cuda = device.type == "cuda"
    dtype = torch.bfloat16 if use_cuda else torch.float32
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype, attn_implementation=args.attn_impl)
    model.to(device)
    if hasattr(model, "disable_talker"):
        model.disable_talker()
    thinker = model.thinker
    thinker.config._name_or_path = str(Path(args.model).resolve())
    install_emotion_adapters(thinker, device, dtype)
    if hasattr(model.config, "thinker_config"):
        model.config.thinker_config.use_cache = False
    thinker.config.use_cache = False
    try:
        thinker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        thinker.gradient_checkpointing_enable()

    if args.resume_from_checkpoint:
        thinker = PeftModel.from_pretrained(thinker, args.resume_from_checkpoint, is_trainable=True)
        load_emotion_adapters(thinker, args.resume_from_checkpoint)
    else:
        thinker = get_peft_model(thinker, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_rank,
            lora_alpha=args.lora_alpha or 2 * args.lora_rank,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        ))
    for peft_config in thinker.peft_config.values():
        peft_config.base_model_name_or_path = str(Path(args.model).resolve())
    model.thinker = thinker
    owner = adapter_owner(thinker)
    # Keep the existing audio/video emotion adapters trainable as requested.
    for parameter in owner.audio_emotion_adapter.parameters():
        parameter.requires_grad = True
    for parameter in owner.video_emotion_adapter.parameters():
        parameter.requires_grad = True
    for module in (owner.visual, owner.audio_tower):
        for parameter in module.parameters():
            parameter.requires_grad = False
    if hasattr(thinker, "enable_input_require_grads"):
        thinker.enable_input_require_grads()

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    batch_sampler = GlobalBatchSampler(
        len(dataset), args.batch_size, rank=rank, world_size=world_size, seed=args.seed)
    loader_kwargs = dict(
        batch_sampler=batch_sampler, collate_fn=lambda rows: collate(rows, processor),
        num_workers=args.dataloader_num_workers, pin_memory=use_cuda,
    )
    if args.dataloader_num_workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    loader = CudaPrefetchLoader(DataLoader(dataset, **loader_kwargs), device, dtype)
    if len(loader) == 0:
        raise ValueError("Dataset has fewer samples than the configured global batch size.")

    if distributed:
        thinker = DDP(thinker, device_ids=[device.index], output_device=device.index,
                      find_unused_parameters=False, broadcast_buffers=False)
        model.thinker = thinker
    trainable = [parameter for parameter in thinker.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.05)
    total_micro_steps = args.num_train_epochs * args.iters_per_epoch
    if args.max_steps > 0:
        total_micro_steps = min(total_micro_steps,
                                 args.max_steps * args.gradient_accumulation_steps)
    total_optimizer_steps = total_micro_steps // args.gradient_accumulation_steps
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    micro_step = 0
    optimizer_step = 0
    start_epoch = 0
    if args.resume_from_checkpoint:
        trainer_state = Path(args.resume_from_checkpoint) / "trainer_state.pt"
        if trainer_state.exists():
            state = torch.load(trainer_state, map_location="cpu", weights_only=False)
            if "optimizer" in state:
                optimizer.load_state_dict(state["optimizer"])
            optimizer_step = int(state.get("step", 0))
            micro_step = int(state.get("micro_step", optimizer_step * args.gradient_accumulation_steps))
            start_epoch = micro_step // args.iters_per_epoch
            if is_main:
                print(f"Resuming from {args.resume_from_checkpoint}: micro_step={micro_step} "
                      f"optimizer_step={optimizer_step}", flush=True)

    thinker.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    for epoch in range(start_epoch, args.num_train_epochs):
        batch_sampler.set_epoch(epoch)
        loader_iter = iter(loader)
        first_iter = micro_step % args.iters_per_epoch if epoch == start_epoch else 0
        for iter_idx in range(first_iter, args.iters_per_epoch):
            if micro_step >= total_micro_steps:
                break
            try:
                batch = next(loader_iter)
            except StopIteration:
                # The paper uses a fixed number of iterations per epoch. If a
                # smaller custom dataset runs out, reshuffle and continue it.
                batch_sampler.set_epoch(epoch + 1)
                loader_iter = iter(loader)
                batch = next(loader_iter)
            lr = set_learning_rate(
                optimizer, micro_step, total_micro_steps, args.warmup_steps,
                args.warmup_learning_rate, args.learning_rate, args.min_learning_rate)
            output = thinker(**batch, return_dict=True)
            loss = output.loss
            token_count = (batch["labels"][:, 1:] != -100).sum().to(device=device, dtype=torch.float32)
            global_token_count = token_count.clone()
            if distributed:
                dist.all_reduce(global_token_count, op=dist.ReduceOp.SUM)
                loss = loss * (token_count * world_size / global_token_count.clamp_min(1.0))
            (loss / args.gradient_accumulation_steps).backward()
            if (micro_step + 1) % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1

            if is_main and (micro_step == 0 or (micro_step + 1) % args.logging_steps == 0):
                print(f"epoch={epoch + 1}/{args.num_train_epochs} "
                      f"iter={iter_idx + 1}/{args.iters_per_epoch} "
                      f"micro_step={micro_step + 1}/{total_micro_steps} "
                      f"optimizer_step={optimizer_step}/{total_optimizer_steps} lr={lr:.8g} "
                      f"loss={output.loss.item():.4f} elapsed={time.perf_counter() - started:.1f}s",
                      flush=True)
            micro_step += 1
        if distributed:
            dist.barrier()
        if epoch + 1 == 30:
            if is_main:
                checkpoint = output_dir / "checkpoint-030"
                checkpoint.mkdir(parents=True, exist_ok=True)
                thinker_to_save = thinker.module if hasattr(thinker, "module") else thinker
                thinker_to_save.save_pretrained(checkpoint)
                processor.save_pretrained(checkpoint)
                save_emotion_adapters(thinker_to_save, checkpoint)
                torch.save({"epoch": epoch + 1, "step": optimizer_step,
                            "micro_step": micro_step,
                            "optimizer": optimizer.state_dict()},
                           checkpoint / "trainer_state.pt")
                print(f"Saved epoch-30 checkpoint: {checkpoint}", flush=True)
            if distributed:
                dist.barrier()
        if micro_step >= total_micro_steps:
            break

    if distributed:
        dist.barrier()
    if is_main:
        checkpoint = output_dir / "checkpoint-final"
        checkpoint.mkdir(parents=True, exist_ok=True)
        thinker_to_save = thinker.module if hasattr(thinker, "module") else thinker
        thinker_to_save.save_pretrained(checkpoint)
        processor.save_pretrained(checkpoint)
        save_emotion_adapters(thinker_to_save, checkpoint)
        torch.save({"step": optimizer_step, "micro_step": micro_step,
                    "optimizer": optimizer.state_dict()},
                   checkpoint / "trainer_state.pt")
        print(f"Training complete: {checkpoint}", flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
