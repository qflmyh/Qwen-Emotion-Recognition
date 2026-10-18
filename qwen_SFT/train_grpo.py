#!/usr/bin/env python
"""Multimodal GRPO using Track 3 reason text as a proxy reward."""
import argparse
import csv
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL = "/mnt/guest/model/Qwen2.5-Omni-3B"
SFT_ADAPTER = "/mnt/guest/model/sft-qwen-mer2025"
DATA_ROOT = "/mnt/share/dataset/MER2025/mer2025"
OUTPUT = "/mnt/guest/project/qwen_demo/qwen_SFT/grpo_output"
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text and speech.")
QUESTION = ("Recognize all possible fine-grained emotional states expressed by the "
            "speaker using the audio, video, and subtitle. Return a concise explanation "
            "that names the emotion(s) and briefly grounds them in the observed cues. "
            "Use exactly this format: <answer>your answer</answer>")


class MERTrack3:
    def __init__(self, root, annotation_file, limit=0):
        root = Path(root)
        annotation_file = Path(annotation_file)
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
                reason = (row.get("reason") or "").strip()
                audio = root / "audio" / f"{name}.wav"
                frames = root / "video" / "sample8frame" / f"{name}.npz"
                if audio.is_file() and frames.is_file() and reason:
                    self.rows.append({
                        "name": name, "reason": reason, "frames": frames,
                        "subtitle": subtitles.get(name, ""), "audio": audio,
                    })
                    if limit and len(self.rows) >= limit:
                        break
        if not self.rows:
            raise ValueError(f"No usable Track 3 rows found in {annotation_file}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index].copy()
        with np.load(row["frames"]) as sample:
            frames = sample["frames"]
        if frames.shape != (3, 8, 224, 224):
            raise ValueError(f"Expected 8 RGB frames in {row['frames']}, got {frames.shape}")
        row["video_frames"] = [Image.fromarray(frame.transpose(1, 2, 0))
                               for frame in frames.transpose(1, 0, 2, 3)]
        row["audio"] = str(row["audio"])
        return row


def answer_text(text):
    match = re.search(r"<answer>(.*?)(?:</answer>|$)", text,
                      flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def word_tokens(text):
    return re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", text.lower())


def rouge_l_f1(prediction, reference):
    predicted = word_tokens(prediction)
    target = word_tokens(reference)
    if not predicted or not target:
        return 0.0
    previous = [0] * (len(target) + 1)
    for token in predicted:
        current = [0]
        for j, gold_token in enumerate(target, 1):
            current.append(previous[j - 1] + 1 if token == gold_token
                           else max(previous[j], current[-1]))
        previous = current
    lcs = previous[-1]
    precision, recall = lcs / len(predicted), lcs / len(target)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def reward_answer(text, gold_reason, format_bonus=0.15):
    answer = answer_text(text)
    if not answer:
        return 0.0
    reward = rouge_l_f1(answer, gold_reason)
    if re.search(r"<answer>", text, flags=re.IGNORECASE):
        reward += format_bonus / 3
    if re.search(r"<answer>.*?</answer>", text, flags=re.IGNORECASE | re.DOTALL):
        reward += format_bonus * 2 / 3
    return reward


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
    parser.add_argument("--annotation_file", default=f"{DATA_ROOT}/track3_train_mercaptionplus.csv")
    parser.add_argument("--output_dir", default=OUTPUT)
    parser.add_argument("--attn_impl", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.0,
                        help="Optional SFT KL coefficient; paper's final objective uses no KL")
    parser.add_argument("--clip_epsilon", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0, help="Use first N samples for smoke tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from_checkpoint", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_generations < 2:
        raise ValueError("GRPO requires at least two generations per prompt")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from peft import PeftModel
    from qwen_omni_utils import process_mm_info
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    dataset = MERTrack3(args.data_root, args.annotation_file, args.limit)
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation=args.attn_impl)
    model.to(device)
    model.disable_talker()
    thinker = PeftModel.from_pretrained(
        model.thinker, args.resume_from_checkpoint or args.sft_adapter, is_trainable=True)
    thinker.set_adapter("default")
    for config in thinker.peft_config.values():
        config.base_model_name_or_path = args.model
    model.thinker = thinker
    for name, module in thinker.named_modules():
        if ".lora_dropout." in name and isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    thinker.config.use_cache = False
    thinker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(thinker, "enable_input_require_grads"):
        thinker.enable_input_require_grads()
    trainable = [parameter for parameter in thinker.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = processor.tokenizer

    if args.beta > 0:
        thinker.load_adapter(args.sft_adapter, adapter_name="reference", is_trainable=False)

    for step in range(1, args.max_steps + 1):
        row = dataset[random.randrange(len(dataset))]
        user_text = f"<subtitle>{row['subtitle']}</subtitle>. {QUESTION}"
        conversation = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                        {"role": "user", "content": [
                            {"type": "audio", "audio": row["audio"]},
                            {"type": "video", "video": row["video_frames"], "sample_fps": 1.0},
                            {"type": "text", "text": user_text}]}]
        prompt = processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True)
        audios, images, videos, _ = process_mm_info(
            [conversation], use_audio_in_video=False, return_video_kwargs=True)
        video_kwargs = {"do_sample_frames": False, "fps": 2.0}
        inputs = processor(text=[prompt], audio=audios, images=images, videos=videos,
                           return_tensors="pt", padding=True, use_audio_in_video=False,
                           **video_kwargs)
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
        rewards = torch.tensor([reward_answer(text, row["reason"])
                                for text in completions],
                               device=device, dtype=torch.float32)
        advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)

        thinker.train()
        optimizer.zero_grad(set_to_none=True)
        current = token_log_probs(thinker, generated, prompt_length, inputs, mask)
        with torch.no_grad():
            if args.beta > 0:
                thinker.set_adapter("reference")
                reference = token_log_probs(thinker, generated, prompt_length, inputs, mask)
                thinker.set_adapter("default")
            else:
                reference = None
        old = current.detach()
        log_ratio = (current - old).clamp(-20, 20)
        ratio = log_ratio.exp()
        adv = advantages.unsqueeze(1)
        clipped = ratio.clamp(1 - args.clip_epsilon, 1 + args.clip_epsilon)
        policy_objective = torch.minimum(ratio * adv, clipped * adv)
        if reference is not None:
            log_ref_ratio = (reference - current).clamp(-20, 20)
            kl = log_ref_ratio.exp() - log_ref_ratio - 1
        else:
            kl = torch.zeros_like(current)
        token_objective = policy_objective - args.beta * kl
        loss = -(token_objective * mask).sum() / mask.sum().clamp_min(1)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        optimizer.step()

        if step % args.log_steps == 0:
            print(f"step={step}/{args.max_steps} loss={loss.item():.4f} "
                  f"reward={rewards.mean().item():.3f} reward_std={rewards.std(unbiased=False).item():.3f} "
                  f"kl={(kl * mask).sum().item() / mask.sum().clamp_min(1).item():.4f} "
                  f"grad_norm={float(grad_norm):.3f} name={row['name']}", flush=True)
            if step <= 3:
                print("completions=" + repr(completions), flush=True)
        if args.save_steps > 0 and step % args.save_steps == 0:
            checkpoint = output_dir / f"checkpoint-{step}"
            thinker.save_pretrained(checkpoint, selected_adapters=["default"])
            processor.save_pretrained(checkpoint)

    checkpoint = output_dir / "checkpoint-final"
    thinker.save_pretrained(checkpoint, selected_adapters=["default"])
    processor.save_pretrained(checkpoint)
    print(f"Training complete: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
