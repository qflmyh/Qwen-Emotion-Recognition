#!/usr/bin/env python
"""Apply AffectGPT's official MER-UniBench post-processing and metrics."""
import argparse
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer


SCORER_MODEL = "/mnt/share/model/Qwen2.5-7B-Instruct"
AFFECTGPT_ROOT = Path("/mnt/guest/source_code/AffectGPT-master/AffectGPT-master/AffectGPT")
EMOTIONS_IEMOCAP = ["happy", "sad", "neutral", "anger"]
EMOTIONS_MELD = ["anger", "joy", "sadness", "neutral", "disgust", "fear", "surprise"]


def prompt_open_labels(reason):
    return ("Please assume the role of an expert in the field of emotions. "
            "We provide clues that may be related to the emotions of the characters. "
            "Based on the provided clues, please identify the emotional states of the main character. "
            "The main character is the one with the most detailed clues. "
            "Please separate different emotional categories with commas and output only the clearly "
            "identifiable emotional categories in a list format. If none are identified, please "
            "output an empty list. Input: We cannot recognize his emotional state; Output: [] "
            "Input: His emotional state is happy, sad, and angry; Output: [happy, sad, angry] "
            f"Input: {reason}; Output: ")


def prompt_sentiment(labels):
    return ("Please act as an expert in the field of emotions. We provide a few words to describe "
            "the emotions of a character. Please choose the most likely sentiment from the given "
            "candidates: [positive, negative, neutral]. Please direct output answer without "
            "analyzing process. Input: [joyful]; Output: positive Input: []; Output: neutral "
            f"Input: {labels}; Output: ")


def batched_generate(model, tokenizer, device, prompts, batch_size, max_new_tokens):
    results = []
    tokenizer.padding_side = "left"
    for offset in range(0, len(prompts), batch_size):
        batch = prompts[offset:offset + batch_size]
        messages = [[{"role": "system", "content": "You are a helpful assistant."},
                     {"role": "user", "content": prompt}] for prompt in batch]
        encoded_text = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                        for m in messages]
        inputs = tokenizer(encoded_text, return_tensors="pt", padding=True, truncation=True,
                           max_length=2048).to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                    pad_token_id=tokenizer.pad_token_id,
                                    eos_token_id=tokenizer.eos_token_id)
        prompt_size = inputs["input_ids"].shape[1]
        results.extend(tokenizer.batch_decode(output[:, prompt_size:], skip_special_tokens=True))
        if (offset // batch_size + 1) % 100 == 0:
            print(f"scorer progress={min(offset + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return [value.strip() for value in results]


def load_official_metrics():
    os.chdir(AFFECTGPT_ROOT)
    sys.path.insert(0, str(AFFECTGPT_ROOT))
    import config
    config.EMOTION_WHEEL_ROOT = str(AFFECTGPT_ROOT / "emotion_wheel")
    package_root = AFFECTGPT_ROOT / "my_affectgpt"
    package = types.ModuleType("my_affectgpt")
    package.__path__ = [str(package_root)]
    evaluation_package = types.ModuleType("my_affectgpt.evaluation")
    evaluation_package.__path__ = [str(package_root / "evaluation")]
    sys.modules.setdefault("my_affectgpt", package)
    sys.modules.setdefault("my_affectgpt.evaluation", evaluation_package)
    qwen_helpers = types.ModuleType("toolkit.utils.qwen")
    qwen_helpers.__all__ = []
    sys.modules.setdefault("toolkit.utils.qwen", qwen_helpers)
    for dependency in ("cv2", "torchaudio"):
        sys.modules.setdefault(dependency, types.ModuleType(dependency))
    if "vllm" not in sys.modules:
        try:
            __import__("vllm")
        except ModuleNotFoundError:
            vllm = types.ModuleType("vllm")
            vllm.LLM = object
            vllm.SamplingParams = object
            sys.modules["vllm"] = vllm
    from my_affectgpt.evaluation.ew_metric import hitrate_metric_calculation, wheel_metric_calculation
    return hitrate_metric_calculation, wheel_metric_calculation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path,
                        default=Path("qwen_SFT/mer_unibench_eval/predictions.jsonl"))
    parser.add_argument("--output", type=Path,
                        default=Path("qwen_SFT/mer_unibench_eval/metrics.json"))
    parser.add_argument("--model", default=SCORER_MODEL)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="debug limit")
    args = parser.parse_args()
    args.predictions = args.predictions.resolve()
    args.output = args.output.resolve()

    records = [json.loads(line) for line in args.predictions.open(encoding="utf-8") if line.strip()]
    records = [record for record in records if not record.get("error")]
    if args.limit:
        records = records[:args.limit]
    if not records:
        raise ValueError("No successful predictions found")

    print(f"Scoring {len(records)} predictions with official EW post-processing", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to(device).eval()
    open_prompts = [prompt_open_labels(item["prediction"]) for item in records]
    opens = batched_generate(model, tokenizer, device, open_prompts, args.batch_size, 96)
    sentiment_indices = [i for i, item in enumerate(records) if item["task"] == "dimension"]
    sentiment_prompts = [prompt_sentiment(opens[i]) for i in sentiment_indices]
    sentiments = batched_generate(model, tokenizer, device, sentiment_prompts, args.batch_size, 12)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    derived = []
    for index, item in enumerate(records):
        item = dict(item)
        item["open_labels"] = opens[index]
        item["sentiment"] = None
        derived.append(item)
    for index, sentiment in zip(sentiment_indices, sentiments):
        derived[index]["sentiment"] = sentiment

    hitrate_metric_calculation, wheel_metric_calculation = load_official_metrics()
    by_dataset = {}
    datasets = sorted({item["dataset"] for item in derived})
    for dataset in datasets:
        rows = [item for item in derived if item["dataset"] == dataset]
        task = rows[0]["task"]
        if task == "discrete":
            labels = EMOTIONS_MELD if dataset == "meld" else EMOTIONS_IEMOCAP if dataset == "iemocapfour" else None
            gold = {}
            pred = {}
            for item in rows:
                value = item["gold"].get("emo")
                if labels is not None:
                    value = labels[int(value)]
                gold[item["name"]] = value
                pred[item["name"]] = item["open_labels"]
            hitrate, mscore = hitrate_metric_calculation(
                name2gt=gold, name2pred=pred, inter_print=False)
            by_dataset[dataset] = {"task": task, "count": len(rows),
                                   "hitrate": float(hitrate), "mscore": float(mscore)}
        elif task == "dimension":
            gold, pred = [], []
            for item in rows:
                try:
                    value = float(item["gold"].get("val"))
                except (TypeError, ValueError):
                    continue
                if value == 0:
                    continue
                gold.append(value > 0)
                sentiment = item.get("sentiment", "").lower()
                pred.append(sentiment.startswith("positive"))
            by_dataset[dataset] = {"task": task, "count": len(gold),
                                   "fscore": float(f1_score(gold, pred, average="weighted")),
                                   "accuracy": float(accuracy_score(gold, pred))}
        elif task == "ovlabel":
            gold = {item["name"]: item["gold"].get("emo", "") for item in rows}
            pred = {item["name"]: item["open_labels"] for item in rows}
            fscore, precision, recall = wheel_metric_calculation(
                name2gt=gold, name2pred=pred, inter_print=False)
            by_dataset[dataset] = {"task": task, "count": len(rows),
                                   "fscore": float(fscore), "precision": float(precision),
                                   "recall": float(recall)}

    primary = [item.get("hitrate", item.get("fscore", 0.0)) for item in by_dataset.values()]
    result = {"dataset_count": len(by_dataset), "sample_count": len(derived),
              "mean_primary_score": float(np.mean(primary)), "datasets": by_dataset}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
