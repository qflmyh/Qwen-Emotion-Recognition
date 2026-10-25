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
import os
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F


ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.IGNORECASE | re.DOTALL)

_EMBEDDER = None
_EMBEDDER_TOKENIZER = None
_TEXT_EMBEDDINGS: dict[str, torch.Tensor] = {}
_TEXT_EMBEDDING_CACHE_LIMIT = 4096
_EMBED_INSTRUCTION = "Given a clause query, calculate the similarity between this clause and the key clue."


def extract_answer(text: str) -> str:
    """Return the answer body, or an empty string for a malformed completion."""
    match = ANSWER_RE.search(text or "")
    return match.group(1).strip() if match else ""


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


def reward_completion(text: str, gold_labels: str | list[str], *, length_penalty: bool = True,
                      visual_cues: str = "", audio_cues: str = "",
                      clue_weight: float = 0.5
                      ) -> tuple[float, float, float, float]:
    """Return ``(total, accuracy, visual, audio)`` for one completion.

    Accuracy remains the official AffectGPT emotion-wheel F1 on ``<answer>``
    with its P3 over-prediction penalty. Visual/audio rewards are OPPO-style
    embedding coverage scores over the complete, unsegmented ``<think>`` text.
    """
    answer = extract_answer(text)
    if not answer:
        accuracy = 0.0
    else:
        predicted = split_labels(answer)
        gold = split_labels(gold_labels) if isinstance(gold_labels, str) else list(gold_labels)
        accuracy = wheel_f1(gold, predicted)
        if length_penalty and len(predicted) > len(gold) and len(gold) > 0:
            import math
            accuracy *= math.log(len(gold)) / math.log(len(predicted))
    visual, audio = clue_similarity_rewards(text, visual_cues, audio_cues)
    total = accuracy + clue_weight * ((visual + audio) / 2.0)
    return float(total), float(accuracy), float(visual), float(audio)


def reward_batch(completions: list[str], gold_labels: str | list[str], *,
                 visual_cues: str = "", audio_cues: str = "",
                 length_penalty: bool = True, clue_weight: float = 0.5):
    clue_scores = clue_similarity_rewards_batch(completions, visual_cues, audio_cues)
    gold = split_labels(gold_labels) if isinstance(gold_labels, str) else list(gold_labels)
    values = []
    for text, (visual, audio) in zip(completions, clue_scores):
        answer = extract_answer(text)
        accuracy = wheel_f1(gold, split_labels(answer)) if answer else 0.0
        if answer and length_penalty:
            import math
            predicted_count = len(split_labels(answer))
            if predicted_count > len(gold) > 0:
                accuracy *= math.log(len(gold)) / math.log(predicted_count)
        total = accuracy + clue_weight * ((visual + audio) / 2.0)
        values.append((float(total), float(accuracy), float(visual), float(audio)))
    return values


def split_cues(value: str) -> list[str]:
    """Split audit annotations on semicolons/newlines, preserving comma phrases."""
    return [part.strip() for part in re.split(r"[;\n]+", str(value or "")) if part.strip()]


def _load_embedder():
    """Load the same local Qwen3-Embedding model used by OPPO's rubric reward."""
    global _EMBEDDER, _EMBEDDER_TOKENIZER
    if _EMBEDDER is not None:
        return
    from transformers import AutoModel, AutoTokenizer

    model_path = os.environ.get("CLUE_EMBEDDER_PATH", "/mnt/share/model/Qwen3-Embedding-0.6B")
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Clue reward embedding model not found: {model_path}")
    device = os.environ.get("CLUE_EMBED_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    _EMBEDDER_TOKENIZER = AutoTokenizer.from_pretrained(model_path)
    _EMBEDDER_TOKENIZER.padding_side = "left"
    _EMBEDDER = AutoModel.from_pretrained(model_path, torch_dtype=dtype).to(device).eval()
    for parameter in _EMBEDDER.parameters():
        parameter.requires_grad_(False)
    print(f"[clue_reward] Loaded Qwen3-Embedding from {model_path} on {device} ({dtype})", flush=True)


def _last_token_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return hidden[:, -1]


def _encode_texts(texts: list[str]) -> torch.Tensor | None:
    if not texts:
        return None
    _load_embedder()
    device = next(_EMBEDDER.parameters()).device
    new_texts = list(dict.fromkeys(text for text in texts if text not in _TEXT_EMBEDDINGS))
    current_vectors = {text: _TEXT_EMBEDDINGS[text] for text in texts
                       if text in _TEXT_EMBEDDINGS}
    if new_texts:
        prompts = [f"Instruct: {_EMBED_INSTRUCTION}\nQuery: {text}" for text in new_texts]
        encoded = _EMBEDDER_TOKENIZER(prompts, padding=True, truncation=True,
                                      max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = _EMBEDDER(**encoded)
            vectors = F.normalize(_last_token_pool(output.last_hidden_state,
                                                   encoded["attention_mask"]), p=2, dim=1)
        for text, vector in zip(new_texts, vectors.float().cpu()):
            # Keep this call's vectors independently of the bounded LRU cache:
            # inserting new items can evict an older item also requested by
            # this same batch, which otherwise causes a KeyError at stack time.
            current_vectors[text] = vector
            if len(_TEXT_EMBEDDINGS) >= _TEXT_EMBEDDING_CACHE_LIMIT:
                _TEXT_EMBEDDINGS.pop(next(iter(_TEXT_EMBEDDINGS)))
            _TEXT_EMBEDDINGS[text] = vector
    return torch.stack([current_vectors[text] for text in texts]).to(device)


def _think_text(text: str) -> str:
    think_match = THINK_RE.search(text or "")
    return think_match.group(1).strip() if think_match else ""


def _modality_coverage(pred_text: str, cue_text: str) -> float:
    return _modality_coverage_batch([pred_text], cue_text)[0]


def _modality_coverage_batch(pred_texts: list[str], cue_text: str) -> list[float]:
    cues = split_cues(cue_text)
    results = [0.0] * len(pred_texts)
    if not cues:
        return results
    sentence_groups = []
    flat_sentences = []
    for text in pred_texts:
        sentences = [s.strip() for s in re.split(r"[。！？!?\.\n]+", text) if s.strip()]
        if not sentences and text.strip():
            sentences = [text.strip()]
        sentence_groups.append(sentences)
        flat_sentences.extend(sentences)
    if not flat_sentences:
        return results
    # Embed every completion sentence in one batch; cache keeps the reference
    # cue vectors across updates and avoids a separate model call per sample.
    flat_embs = _encode_texts(flat_sentences)
    cue_embs = _encode_texts(cues)
    threshold = 0.5
    offset = 0
    for i, sentences in enumerate(sentence_groups):
        if sentences:
            sims = flat_embs[offset:offset + len(sentences)] @ cue_embs.T
            scores = torch.relu(sims.max(dim=0).values - threshold).div(1.0 - threshold)
            results[i] = float(scores.mean().item())
        offset += len(sentences)
    return results


def clue_similarity_rewards(text: str, visual_cues: str, audio_cues: str) -> tuple[float, float]:
    """Score the whole think text separately against each modality's references.

    This follows OPPO's unsegmented reasoning format: the model does not need
    to emit explicit ``<video>`` or ``<audio>`` sub-tags.
    """
    think = _think_text(text)
    return (_modality_coverage(think, visual_cues),
            _modality_coverage(think, audio_cues))


def clue_similarity_rewards_batch(texts: list[str], visual_cues: str,
                                  audio_cues: str) -> list[tuple[float, float]]:
    think_texts = [_think_text(text) for text in texts]
    visual_scores = _modality_coverage_batch(think_texts, visual_cues)
    audio_scores = _modality_coverage_batch(think_texts, audio_cues)
    return list(zip(visual_scores, audio_scores))

