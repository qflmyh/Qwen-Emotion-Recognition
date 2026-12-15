#!/usr/bin/env python
"""Rewards used by the AffectGPT-R1 style RL stage.

The released AffectGPT-RL code evaluates each completion with the level-1
emotion-wheel F1.  This module keeps that implementation as the source of
truth and only adds parsing for the Qwen-Omni ``<answer>`` format plus the
released P3 prediction-count penalty.
"""
from __future__ import annotations

import re
import sys
import types
from functools import lru_cache
from pathlib import Path


ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.IGNORECASE | re.DOTALL)


def extract_answer(text: str) -> str:
    """Return the answer body, or an empty string for a malformed completion."""
    match = ANSWER_RE.search(text or "")
    return match.group(1).strip() if match else ""


def extract_reflection_answer(text: str) -> str:
    """Extract the first answer body from a continuation after an answer prompt."""
    answer = extract_answer(text)
    if answer:
        return answer
    body = re.split(r"</answer>", text or "", maxsplit=1, flags=re.IGNORECASE)[0]
    body = re.split(r"\b(?:Human|Assistant):", body, maxsplit=1, flags=re.IGNORECASE)[0]
    return body.strip().strip("` \t\r\n")


def extract_modality_cues(text: str) -> str:
    """Return the complete unsegmented think text for one reflection pass.

    qwen-grpo-oppo does not require explicit audio/video tags. The prompt asks
    the model to describe both visual and vocal evidence inside one think span.
    """
    match = THINK_RE.search(text or "")
    return match.group(1).strip() if match else ""


def strict_format(text: str) -> bool:
    """Return whether a completion contains exactly one answer-only tag pair."""
    return bool(re.fullmatch(
        r"<answer>.*?</answer>",
        (text or "").strip(), flags=re.IGNORECASE | re.DOTALL))


def split_labels(value: str) -> list[str]:
    """Parse the comma-separated open-vocabulary labels used by MER2025."""
    value = str(value or "").strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    # The annotations are comma separated.  Keeping phrases intact is
    # important because the wheel mapping contains multi-word labels.
    labels = [item.strip().strip("'\"").lower() for item in value.split(",")]
    return [item for item in labels if item]


@lru_cache(maxsize=1)
def _load_official_metric():
    """Load the released EW implementation without requiring vLLM at import.

    ``ew_metric.py`` imports vLLM and a few media libraries even though the
    reward path only needs the wheel tables.  Small stubs keep this training
    process independent of those optional inference dependencies.
    """
    root = Path("/mnt/guest/source_code/AffectGPT-master/AffectGPT-master/AffectGPT-RL")
    if not root.exists():
        raise FileNotFoundError(f"AffectGPT-RL source directory not found: {root}")
    sys.path.insert(0, str(root))
    import config as affect_config
    affect_config.EMOTION_WHEEL_ROOT = str(root / "emotion_wheel")

    package_root = root / "my_affectgpt"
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
    from my_affectgpt.evaluation.ew_metric import wheel_metric_calculation
    return wheel_metric_calculation


def wheel_f1(gold_labels: str | list[str], predicted_labels: str | list[str]) -> float:
    """Compute the official average level-1 emotion-wheel F1 for one item."""
    if isinstance(gold_labels, str):
        gold_labels = split_labels(gold_labels)
    if isinstance(predicted_labels, str):
        predicted_labels = split_labels(predicted_labels)
    gold = ", ".join(gold_labels) or "neutral"
    pred = ", ".join(predicted_labels) or "neutral"
    metric = _load_official_metric()
    score, _, _ = metric(
        name2gt={"sample": gold}, name2pred={"sample": pred},
        process_names=["sample"], inter_print=False, level="level1")
    return float(score)


def reward_completion(text: str, gold_labels: str | list[str], *,
                      reflection_labels: str | list[str] | None = None,
                      length_penalty: bool = True, reflection_weight: float = 0.5,
                      consistency_weight: float = 0.2
                      ) -> tuple[float, float, float, float]:
    """Return ``(total, answer_accuracy, reflection_accuracy, consistency)``."""
    answer = extract_answer(text)
    gold = split_labels(gold_labels) if isinstance(gold_labels, str) else list(gold_labels)
    predicted = []
    if not answer:
        accuracy = 0.0
    else:
        predicted = split_labels(answer)
        accuracy = wheel_f1(gold, predicted)
        if length_penalty and len(predicted) > len(gold) and len(gold) > 0:
            import math
            accuracy *= math.log(len(gold)) / math.log(len(predicted))

    reflection = 0.0
    reflected = []
    if reflection_labels:
        reflected = (split_labels(reflection_labels) if isinstance(reflection_labels, str)
                     else list(reflection_labels))
        if reflected:
            reflection = wheel_f1(gold, reflected)

    # Compare the first answer and the reflection after emotion-wheel mapping.
    # Empty outputs receive no consistency reward; otherwise two empty outputs
    # could both be interpreted as ``neutral`` by the official metric.
    consistency = wheel_f1(predicted, reflected) if predicted and reflected else 0.0
    total = (accuracy + reflection_weight * reflection
             + consistency_weight * consistency)
    return float(total), float(accuracy), float(reflection), float(consistency)


def reward_batch(completions: list[str], gold_labels: str | list[str], *,
                 reflection_labels: list[str] | None = None,
                 length_penalty: bool = True, reflection_weight: float = 0.5,
                 consistency_weight: float = 0.2):
    if reflection_labels is None:
        reflection_labels = [""] * len(completions)
    if len(reflection_labels) != len(completions):
        raise ValueError("reflection_labels must have one item per completion")
    values = [reward_completion(item, gold_labels, reflection_labels=reflection,
                                length_penalty=length_penalty,
                                reflection_weight=reflection_weight,
                                consistency_weight=consistency_weight)
              for item, reflection in zip(completions, reflection_labels)]
    return values

