#!/usr/bin/env python
"""将 MER2025 转换为 Qwen2.5-Omni 音频+文本 SFT 数据集（JSONL）。

参考 /mnt/guest/train_qwen25omni_affectgpt_b_20260923.py 的数据构造方式：
  - 标签任务(track2 openset)：多标签情绪识别
  - 描述任务(track3 reason)：情绪推理描述
  - 混合任务(hybrid)：每个样本随机取标签或描述，比例 1:1（AffectGPT style）

输出格式为音频+文本 SFT JSONL，每行包含 messages 和独立 WAV 路径。

用法示例：
  python prepare_data.py                                   # 默认 hybrid，全量
  python prepare_data.py --task label --out qwen_SFT/data/mer2025_track2_train_full.jsonl
  python prepare_data.py --task description --limit 200
"""
import argparse
import csv
import json
import random
import shutil
import subprocess
from pathlib import Path

DEFAULT_ROOT = "/mnt/share/dataset/MER2025/mer2025"
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory inputs and generating text and speech.")
LABEL_Q = "Please recognize all possible emotional states of the character."
DESC_Q = "Please infer the person's emotional state and provide your reasoning process."


def labels_from_csv(s):
    """解析 track2 的 openset 字段，如 "[anger, frustration]" -> ["anger", "frustration"]。"""
    s = str(s).strip()
    if not (s.startswith("[") and s.endswith("]")):
        return [s] if s else ["neutral"]
    return [x.strip().strip("'\"") for x in s[1:-1].split(",") if x.strip()] or ["neutral"]


def load_subs(path):
    """加载 subtitle_chieng.csv 的英文列，缺失时返回空表。"""
    path = Path(path)
    if not path.exists():
        return {}
    return {r["name"]: (r.get("english") or "").strip() for r in csv.DictReader(open(path))}


def extract_audio(video_path, audio_path):
    audio_path = Path(audio_path)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    if audio_path.exists() and audio_path.stat().st_size > 0:
        return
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


def build(root, task, seed, audio_dir):
    root = Path(root)
    audio_dir = Path(audio_dir).resolve()
    labels = {r["name"]: labels_from_csv(r["openset"])
              for r in csv.DictReader(open(root / "track2_train_mercaptionplus.csv"))}
    reasons = {r["name"]: r["reason"]
               for r in csv.DictReader(open(root / "track3_train_mercaptionplus.csv"))}
    subtitles = load_subs(root / "subtitle_chieng.csv")

    if task == "label":
        names = [n for n in labels if (root / "video" / f"{n}.mp4").exists()]
    elif task == "description":
        names = [n for n in reasons if (root / "video" / f"{n}.mp4").exists()]
    else:  # hybrid：与 AffectGPT 一致，要求标签与描述都存在
        names = [n for n in labels
                 if n in reasons and (root / "video" / f"{n}.mp4").exists()]

    rng = random.Random(seed)
    samples = []
    for name in names:
        if task == "label":
            question, answer = LABEL_Q, "The character's emotional state is " + ", ".join(labels[name]) + "."
        elif task == "description":
            question, answer = DESC_Q, reasons[name]
        else:
            # 每个样本只取一种任务，避免同一 name 在数据集中重复出现
            if rng.random() < 0.5:
                question, answer = LABEL_Q, "The character's emotional state is " + ", ".join(labels[name]) + "."
            else:
                question, answer = DESC_Q, reasons[name]

        subtitle = subtitles.get(name, "")
        video_path = root / "video" / f"{name}.mp4"
        audio_path = audio_dir / f"{name}.wav"
        extract_audio(video_path, audio_path)
        user = ("The video contains visual and audio information. "
                f"The subtitle is: <subtitle>{subtitle}</subtitle>. " + question)
        user = user.replace("The video contains visual and audio information. ",
                            "The audio contains vocal information. ")
        samples.append({
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ],
            "audios": [str(audio_path)],
            "name": name,
            "subtitle": subtitle,
            "task": task,
            "label_answer": ("The character's emotional state is " + ", ".join(labels[name]) + "."
                             if name in labels else ""),
            "description_answer": reasons.get(name, ""),
        })
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT, help="MER2025 mer2025 数据目录")
    ap.add_argument("--audio_dir", default=None,
                    help="WAV 缓存目录；默认写到输出 JSONL 同目录的 audio/")
    ap.add_argument("--task", choices=["label", "description", "hybrid"], default="hybrid",
                    help="label=track2 多标签；description=track3 推理描述；hybrid=两者 1:1 混合")
    ap.add_argument("--out", default="qwen_SFT/data/mer2025_train_hybrid.jsonl",
                    help="输出 jsonl 路径")
    ap.add_argument("--limit", type=int, default=0, help="仅取前 N 条（用于快速冒烟测试，0 表示全量）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    audio_dir = args.audio_dir or str(out.parent / "audio")
    samples = build(args.root, args.task, args.seed, audio_dir)
    if args.limit > 0:
        samples = samples[:args.limit]

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"task={args.task} wrote {len(samples)} samples -> {out}")


if __name__ == "__main__":
    main()
