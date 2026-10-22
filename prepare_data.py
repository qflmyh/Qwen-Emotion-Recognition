#!/usr/bin/env python
"""Prepare MER-Caption+ samples for Qwen2.5-Omni SFT.

AffectGPT-R1's cold-start target combines descriptive emotion reasoning and
open-vocabulary labels as <think>reason</think><answer>label1, label2</answer>.
The original video is kept so Qwen-Omni receives its visual and audio streams.
"""
import argparse
import csv
import json
from pathlib import Path

DEFAULT_ROOT = "/mnt/share/dataset/MER2025/mer2025"
DEFAULT_OUT = "qwen_SFT/data/mer2025_train_hybrid.jsonl"
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text and speech.")
LABEL_Q = "Please recognize all possible emotional states of the character."
OPPO_EMOTION_Q = (
    "As an expert in the field of emotions, please focus on the facial expressions, "
    "body movements, tone, subtitle content, and other audiovisual cues in the video "
    "to discern clues "
    "related to the emotions of the individual. Please provide a detailed description "
    "and ultimately predict the emotional state of the individual in the video."
)
FORMAT_Q = ("Output the thinking process in <think> </think> tags and the final answer "
            "in <answer> </answer> tags.")


def labels_from_csv(value):
    value = str(value or "").strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    labels = [part.strip().strip("'\"") for part in value.split(",") if part.strip()]
    return labels or ["neutral"]


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build(root, task):
    root = Path(root)
    labels = {r["name"]: labels_from_csv(r.get("openset"))
              for r in read_csv(root / "track2_train_mercaptionplus.csv")}
    reasons = {r["name"]: (r.get("reason") or "").strip()
               for r in read_csv(root / "track3_train_mercaptionplus.csv")}
    subtitle_path = root / "subtitle_chieng.csv"
    subtitles = ({r["name"]: (r.get("english") or "").strip()
                  for r in read_csv(subtitle_path)} if subtitle_path.exists() else {})
    names = [n for n in labels if n in reasons and reasons[n]
             and (root / "video" / f"{n}.mp4").exists()]
    samples = []
    for name in names:
        label_text = ", ".join(labels[name])
        if task == "hybrid":
            question = f"{OPPO_EMOTION_Q} {FORMAT_Q}"
            answer = f"<think>{reasons[name]}</think><answer>{label_text}</answer>"
        elif task == "label":
            question, answer = LABEL_Q, f"<answer>{label_text}</answer>"
        else:
            question = "Please explain the person's emotional state and your reasoning process."
            answer = f"<think>{reasons[name]}</think>"
        subtitle = subtitles.get(name, "")
        user = ("The video contains visual and audio information. "
                f"The subtitle is: <subtitle>{subtitle}</subtitle>. {question}")
        samples.append({
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ],
            "videos": [str(root / "video" / f"{name}.mp4")],
            "name": name, "task": task, "subtitle": subtitle,
            "label_answer": f"<answer>{label_text}</answer>",
            "description_answer": f"<think>{reasons[name]}</think>",
        })
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=DEFAULT_ROOT, help="MER2025/mer2025 directory")
    parser.add_argument("--task", choices=["hybrid", "label", "description"], default="hybrid")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=0, help="0 means all samples")
    args = parser.parse_args()
    samples = build(args.root, args.task)
    if args.limit > 0:
        samples = samples[:args.limit]
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"task={args.task} wrote {len(samples)} samples -> {output}")


if __name__ == "__main__":
    main()
