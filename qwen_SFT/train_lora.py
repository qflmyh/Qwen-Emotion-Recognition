#!/usr/bin/env python
"""AffectGPT-style multimodal SFT for Qwen2.5-Omni using MER-Caption+."""
import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
os.environ.setdefault("USE_AUDIO_IN_VIDEO", "0")
os.environ.setdefault("MAX_PIXELS", "200704")
os.environ.setdefault("VIDEO_MAX_PIXELS", "200704")
os.environ.setdefault("FPS_MAX_FRAMES", "8")

import torch
from torch.utils.data import DataLoader, Dataset

SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory inputs and generating text and speech.")
LABEL_Q = "Please recognize all possible emotional states of the character."
DESC_Q = "Please infer the person's emotional state and provide your reasoning process."
DEFAULT_MODEL = "/mnt/guest/model/Qwen2.5-Omni-3B"
DEFAULT_DATA = "/mnt/guest/project/qwen_demo/qwen_SFT/data/mer2025_train_hybrid.jsonl"
DEFAULT_OUTPUT = "/mnt/guest/project/qwen_demo/qwen_SFT/output"
DEFAULT_ROOT = "/mnt/share/dataset/MER2025/mer2025"
DEFAULT_AUDIO_DIR = "/mnt/guest/project/qwen_demo/qwen_SFT/data/audio"


def extract_audio(video_path, audio_path):
    audio_path = Path(audio_path)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    if audio_path.exists() and audio_path.stat().st_size > 0:
        return str(audio_path)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to extract audio from MER2025 videos.")
    result = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(video_path),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio_path)],
        capture_output=True, text=True)
    if result.returncode:
        audio_path.unlink(missing_ok=True)
        raise RuntimeError(f"Audio extraction failed for {video_path}: {result.stderr.strip()}")
    return str(audio_path)


class EmotionAdapter(torch.nn.Module):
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


def install_audio_emotion_adapter(thinker):
    hidden_size = int(thinker.config.text_config.hidden_size)
    reference = next(thinker.parameters())
    thinker.audio_emotion_adapter = EmotionAdapter(hidden_size).to(
        device=reference.device, dtype=reference.dtype)
    audio_features = thinker.get_audio_features

    def adapted_audio(self, *args, **kwargs):
        return self.audio_emotion_adapter(audio_features(*args, **kwargs))

    thinker.get_audio_features = types.MethodType(adapted_audio, thinker)


class MERCaptionPlus(Dataset):
    def __init__(self, paths, seed=42, data_root=DEFAULT_ROOT,
                 audio_dir=DEFAULT_AUDIO_DIR):
        self.rows = []
        self.audio_dir = Path(audio_dir)
        legacy_hybrid = False
        for path in paths:
            legacy_hybrid |= "hybrid" in Path(path).stem
            with Path(path).open(encoding="utf-8") as f:
                self.rows.extend(json.loads(line) for line in f if line.strip())
        if not self.rows:
            raise ValueError("The training dataset is empty.")
        random.seed(seed)
        if legacy_hybrid and any("label_answer" not in row for row in self.rows):
            root = Path(data_root)
            labels = {}
            reasons = {}
            subtitles = {}
            try:
                with (root / "track2_train_mercaptionplus.csv").open(encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        value = row["openset"].strip().strip("[]")
                        labels[row["name"]] = [part.strip().strip("'\"")
                                               for part in value.split(",") if part.strip()]
                with (root / "track3_train_mercaptionplus.csv").open(encoding="utf-8") as f:
                    reasons = {row["name"]: row["reason"] for row in csv.DictReader(f)}
                with (root / "subtitle_chieng.csv").open(encoding="utf-8") as f:
                    subtitles = {row["name"]: (row.get("english") or "").strip()
                                 for row in csv.DictReader(f)}
            except OSError as exc:
                raise FileNotFoundError(
                    "Legacy hybrid JSONL lacks dynamic targets; regenerate it with prepare_data.py "
                    "or make the MER2025 CSV files available.") from exc
            for row in self.rows:
                name = Path(row["videos"][0]).stem
                if name in labels and name in reasons:
                    row["task"] = "hybrid"
                    row["name"] = name
                    row["subtitle"] = subtitles.get(name, "")
                    row["label_answer"] = (
                        "The character's emotional state is " + ", ".join(labels[name]) + ".")
                    row["description_answer"] = reasons[name]
        for row in self.rows:
            audios = row.get("audios")
            if audios:
                row["audio"] = audios[0]
            else:
                videos = row.get("videos", [])
                if not videos:
                    raise ValueError("Each sample must provide an audio path or a video path for audio extraction.")
                video_path = Path(videos[0])
                row["audio"] = extract_audio(
                    video_path, self.audio_dir / f"{video_path.stem}.wav")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        messages = row["messages"]
        user_text = next(m["content"] for m in messages if m["role"] == "user")
        user_text = user_text.replace("<video>", "").replace(
            "The video contains visual and audio information.",
            "The audio contains vocal information.")
        if (row.get("task") == "hybrid" and row.get("label_answer")
                and row.get("description_answer")):
            label_task = random.random() < 0.5
            question = LABEL_Q if label_task else DESC_Q
            user_text = user_text.replace(LABEL_Q, "").replace(DESC_Q, "").strip()
            answer = row["label_answer"] if label_task else row["description_answer"]
        else:
            assistant = next(m["content"] for m in messages if m["role"] == "assistant")
            answer = assistant
            question = LABEL_Q if LABEL_Q in user_text else DESC_Q
        subtitle = row.get("subtitle")
        if subtitle is not None:
            user_text = ("The video contains visual and audio information. "
                         f"The subtitle is: <subtitle>{subtitle}</subtitle>. {question}")
        elif question not in user_text:
            user_text = f"{user_text} {question}"
        return {
            "user": user_text,
            "answer": answer,
            "audio": row["audio"],
        }


def move_inputs(inputs, device):
    for key, value in list(inputs.items()):
        if torch.is_tensor(value):
            dtype = torch.bfloat16 if value.is_floating_point() else value.dtype
            inputs[key] = value.to(device=device, dtype=dtype)
    return inputs


def collate(rows, processor, device):
    from qwen_omni_utils import process_audio_info

    conversations = []
    full_text = []
    for row in rows:
        conversations.append([
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [
                {"type": "audio", "audio": row["audio"]},
                {"type": "text", "text": row["user"]},
            ]},
        ])
        full_text.append(processor.apply_chat_template(
            conversations[-1] + [{"role": "assistant", "content": [
                {"type": "text", "text": row["answer"]}]}],
            add_generation_prompt=False, tokenize=False))

    audios = process_audio_info(conversations, use_audio_in_video=False)
    inputs = processor(
        text=full_text, audio=audios,
        return_tensors="pt", padding=True, use_audio_in_video=False)

    labels = torch.full_like(inputs["input_ids"], -100)
    marker = processor.tokenizer(
        "<|im_start|>assistant\n", add_special_tokens=False).input_ids
    for i, ids_tensor in enumerate(inputs["input_ids"]):
        ids = ids_tensor.tolist()
        starts = [j + len(marker) for j in range(len(ids) - len(marker) + 1)
                  if ids[j:j + len(marker)] == marker]
        if not starts:
            raise RuntimeError("Could not locate the assistant response boundary.")
        labels[i, starts[-1]:] = inputs["input_ids"][i, starts[-1]:]
    if "attention_mask" in inputs:
        labels.masked_fill_(inputs["attention_mask"] == 0, -100)
    inputs["labels"] = labels
    return move_inputs(inputs, device)


def save_extra_adapters(thinker, output_dir):
    owner = thinker.get_base_model() if hasattr(thinker, "get_base_model") else thinker
    torch.save(owner.audio_emotion_adapter.state_dict(),
               Path(output_dir) / "audio_emotion_adapter.pt")


def load_extra_adapters(thinker, checkpoint):
    path = Path(checkpoint) / "audio_emotion_adapter.pt"
    if not path.exists():
        path = Path(checkpoint) / "emotion_adapters.pt"
    if path.exists():
        owner = thinker.get_base_model() if hasattr(thinker, "get_base_model") else thinker
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "audio" in state and isinstance(state["audio"], dict):
            state = state["audio"]
        owner.audio_emotion_adapter.load_state_dict(state)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default=DEFAULT_DATA, help="Comma-separated JSONL files")
    parser.add_argument("--data_root", default=DEFAULT_ROOT,
                        help="MER2025 CSV root; used to enrich older hybrid JSONL files")
    parser.add_argument("--audio_dir", default=DEFAULT_AUDIO_DIR,
                        help="Cache directory for audio extracted from legacy video-only JSONL")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--attn_impl", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=float, default=None)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from_checkpoint", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    paths = [p for p in args.dataset.split(",") if p]
    dataset = MERCaptionPlus(
        paths, seed=args.seed, data_root=args.data_root, audio_dir=args.audio_dir)

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_impl)
    model.to(device)
    model.disable_talker()
    thinker = model.thinker
    install_audio_emotion_adapter(thinker)
    model.config.thinker_config.use_cache = False
    thinker.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.resume_from_checkpoint:
        thinker = PeftModel.from_pretrained(
            thinker, args.resume_from_checkpoint, is_trainable=True)
        load_extra_adapters(thinker, args.resume_from_checkpoint)
    else:
        thinker = get_peft_model(thinker, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_rank,
            lora_alpha=args.lora_alpha or 2 * args.lora_rank,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))
    adapter_owner = thinker.get_base_model() if hasattr(thinker, "get_base_model") else thinker
    for parameter in adapter_owner.audio_emotion_adapter.parameters():
        parameter.requires_grad = True
    for module in (thinker.visual, thinker.audio_tower):
        for parameter in module.parameters():
            parameter.requires_grad = False
    if hasattr(thinker, "enable_input_require_grads"):
        thinker.enable_input_require_grads()

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    optimizer = torch.optim.AdamW(
        [p for p in thinker.parameters() if p.requires_grad],
        lr=args.learning_rate, weight_decay=0.05)
    loader = DataLoader(
        dataset, batch_size=args.per_device_train_batch_size, shuffle=True,
        num_workers=args.dataloader_num_workers, drop_last=True, pin_memory=True,
        collate_fn=lambda rows: collate(
            rows, processor, None))
    if len(loader) == 0:
        raise ValueError("Dataset has fewer samples than the configured batch size.")
    steps_per_epoch = len(loader)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.num_train_epochs
    total_updates = (total_steps + args.gradient_accumulation_steps - 1) // args.gradient_accumulation_steps
    warmup_steps = max(1, int(total_updates * args.warmup_ratio))
    output_dir = Path(args.output_dir) / "affectgpt"
    output_dir.mkdir(parents=True, exist_ok=True)
    thinker.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    optimizer_step = 0
    while step < total_steps:
        for batch in loader:
            if step >= total_steps:
                break
            batch = move_inputs(batch, device)
            loss = thinker(**batch, return_dict=True).loss
            (loss / args.gradient_accumulation_steps).backward()
            step += 1
            if step % args.gradient_accumulation_steps == 0 or step == total_steps:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in thinker.parameters() if p.requires_grad], 1.0)
                lr_scale = min(1.0, (optimizer_step + 1) / warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = args.learning_rate * lr_scale
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
            if step % args.logging_steps == 0 or step == 1:
                print(f"step={step}/{total_steps} loss={loss.item():.4f}", flush=True)
    # Save only once, after all training steps finish. This keeps the output
    # directory small and avoids interruptions during periodic checkpointing.
    checkpoint = output_dir / "checkpoint-final"
    checkpoint.mkdir(parents=True, exist_ok=True)
    thinker.save_pretrained(checkpoint)
    processor.save_pretrained(checkpoint)
    save_extra_adapters(thinker, checkpoint)
    print(f"Training complete: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
