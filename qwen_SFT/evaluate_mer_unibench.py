#!/usr/bin/env python
"""Run Qwen2.5-Omni GRPO adapter on AffectGPT's MER-UniBench test protocol."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image


ROOT = Path("/mnt/share/dataset/mer-unibench")
MODEL = "/mnt/guest/model/Qwen2.5-Omni-3B"
ADAPTER = "/mnt/guest/project/qwen_demo/qwen_SFT/grpo_output/checkpoint-final"
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text and speech.")
QUESTION = "Please recognize all possible emotional states of the character."


def csv_map(path, value_column):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["name"]: (row.get(value_column) or "").strip()
                for row in csv.DictReader(handle)}


def load_corpus(path, key):
    return np.load(path, allow_pickle=True)[key].item()


def benchmark_datasets(root):
    specs = [
        ("cmumosei", "cmumosei-process", "label.npz", "test_corpus", "subaudio", "subvideo_new", "transcription-engchi-polish.csv", "english", "dimension"),
        ("cmumosi", "cmumosi-process", "label.npz", "test_corpus", "subaudio", "subvideo", "transcription-engchi-polish.csv", "english", "dimension"),
        ("iemocapfour", "iemocap-process", "label_4way.npz", "whole_corpus", "subaudio", "subvideo-tgt", "transcription-engchi-polish.csv", "english", "discrete"),
        ("meld", "meld-process", "label.npz", "test_corpus", "subaudio", "subvideo", "transcription-engchi-polish.csv", "english", "discrete"),
        ("mer2023", "mer2023-dataset-process", "label-6way.npz", "test1_corpus", "audio", "video", "transcription-engchi-polish.csv", "english", "discrete"),
        ("mer2024", "mer2024-dataset-process", "label-6way.npz", "test1_corpus", "audio", "video", "transcription_merge.csv", "chinese", "discrete"),
        ("sims", "sims-process", "label.npz", "test_corpus", "audio", "video", "transcription-engchi-polish.csv", "english", "dimension"),
        ("simsv2", "simsv2-process", "label.npz", "test_corpus", "audio", "video_new", "transcription-engchi-polish.csv", "english", "dimension"),
    ]
    datasets = []
    for (name, folder, label_file, split, audio_dir, video_dir,
         transcript_file, transcript_column, task) in specs:
        base = root / folder
        corpus = load_corpus(base / label_file, split)
        if name == "iemocapfour":
            corpus = {sample: value for sample, value in corpus.items()
                      if len(sample) > 4 and sample[4] == "5"}
        subtitles = csv_map(base / transcript_file, transcript_column)
        datasets.append({"name": name, "task": task, "base": base,
                         "corpus": corpus, "subtitles": subtitles,
                         "audio_dir": audio_dir, "video_dir": video_dir})

    base = root / "ovmerdplus-process"
    gold = csv_map(base / "ovlabel.csv", "openset")
    subtitles = csv_map(base / "subtitle_eng.csv", "sentence")
    datasets.append({"name": "ovmerdplus", "task": "ovlabel", "base": base,
                     "corpus": {name: {"emo": value} for name, value in gold.items()},
                     "subtitles": subtitles, "audio_dir": "audio", "video_dir": "video"})
    return datasets


def video_frames(path, count=8):
    import decord
    reader = decord.VideoReader(str(path), ctx=decord.cpu(0), width=224, height=224)
    if len(reader) < 1:
        raise ValueError(f"empty video: {path}")
    indices = np.linspace(0, len(reader) - 1, count).round().astype(int)
    frames = reader.get_batch(indices).asnumpy()
    return [Image.fromarray(frame) for frame in frames]


def find_video(folder, name):
    for suffix in (".mp4", ".avi", ".mov"):
        path = folder / f"{name}{suffix}"
        if path.is_file():
            return path
    return None


def move_inputs(inputs, device):
    return {key: value.to(device=device,
                          dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
            if torch.is_tensor(value) else value
            for key, value in inputs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, default=ROOT)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", default=ADAPTER)
    parser.add_argument("--output", type=Path,
                        default=Path("qwen_SFT/mer_unibench_eval/predictions.jsonl"))
    parser.add_argument("--limit", type=int, default=0, help="debug limit per dataset")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    from peft import PeftModel
    from qwen_omni_utils import process_mm_info
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    datasets = benchmark_datasets(args.dataset_root)
    expected = sum(len(dataset["corpus"]) for dataset in datasets)
    print(f"MER-UniBench: {len(datasets)} datasets, {expected} test samples", flush=True)
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.disable_talker()
    thinker = PeftModel.from_pretrained(model.thinker, args.adapter, is_trainable=False)
    thinker.eval()
    thinker.config.use_cache = True
    model.thinker = thinker
    tokenizer = processor.tokenizer
    args.output.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if args.output.exists():
        with args.output.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                    done.add((item["dataset"], item["name"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    processed = len(done)
    with args.output.open("a", encoding="utf-8") as handle:
        for dataset in datasets:
            name, base = dataset["name"], dataset["base"]
            corpus = dataset["corpus"]
            names = list(corpus)
            if args.limit:
                names = names[:args.limit]
            audio_root, video_root = base / dataset["audio_dir"], base / dataset["video_dir"]
            print(f"dataset={name} samples={len(names)} task={dataset['task']}", flush=True)
            for index, sample in enumerate(names, 1):
                if (name, sample) in done:
                    continue
                audio_path = audio_root / f"{sample}.wav"
                video_path = find_video(video_root, sample)
                try:
                    if not audio_path.is_file() or video_path is None:
                        raise FileNotFoundError(f"missing modality: audio={audio_path.is_file()} video={video_path}")
                    frames = video_frames(video_path)
                    subtitle = dataset["subtitles"].get(sample, "")
                    conversation = [
                        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                        {"role": "user", "content": [
                            {"type": "audio", "audio": str(audio_path)},
                            {"type": "video", "video": frames, "sample_fps": 2.0},
                            {"type": "text", "text": f"Subtitle: {subtitle}\n{QUESTION}"},
                        ]},
                    ]
                    prompt = processor.apply_chat_template(
                        conversation, tokenize=False, add_generation_prompt=True)
                    audios, images, videos, _ = process_mm_info(
                        [conversation], use_audio_in_video=False, return_video_kwargs=True)
                    inputs = processor(text=[prompt], audio=audios, images=images, videos=videos,
                                       return_tensors="pt", padding=True, use_audio_in_video=False,
                                       do_sample_frames=False, fps=2.0)
                    inputs = move_inputs(inputs, device)
                    with torch.inference_mode():
                        generated = model.generate(
                            **inputs, return_audio=False,
                            thinker_max_new_tokens=args.max_new_tokens,
                            thinker_do_sample=True, thinker_temperature=1.0,
                            thinker_top_p=0.9,
                            thinker_pad_token_id=tokenizer.pad_token_id)
                    prompt_length = inputs["input_ids"].shape[1]
                    text = tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True)
                    record = {"dataset": name, "task": dataset["task"], "name": sample,
                              "gold": corpus[sample], "subtitle": subtitle,
                              "prediction": text, "error": None}
                except torch.cuda.OutOfMemoryError as exc:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    record = {"dataset": name, "task": dataset["task"], "name": sample,
                              "gold": corpus[sample], "subtitle": dataset["subtitles"].get(sample, ""),
                              "prediction": "", "error": f"CUDA OOM: {exc}"}
                    print(f"OOM dataset={name} sample={sample}; continuing", flush=True)
                except Exception as exc:
                    record = {"dataset": name, "task": dataset["task"], "name": sample,
                              "gold": corpus[sample], "subtitle": dataset["subtitles"].get(sample, ""),
                              "prediction": "", "error": f"{type(exc).__name__}: {exc}"}
                    print(f"ERROR dataset={name} sample={sample}: {record['error']}", flush=True)
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                handle.flush()
                done.add((name, sample))
                processed += 1
                if processed % 25 == 0 or index == 1:
                    print(f"progress={processed}/{expected} dataset={name} index={index}/{len(names)}",
                          flush=True)

    print(f"Inference complete: {args.output} ({processed}/{expected} records)", flush=True)


if __name__ == "__main__":
    main()
