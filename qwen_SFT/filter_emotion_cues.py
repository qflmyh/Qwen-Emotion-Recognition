#!/usr/bin/env python3
"""Conservatively remove non-affective scene/identity/recording cues from MER CSV.

The input CSV must contain ``name``, ``visual_cues`` and ``audio_cues``. Cue
phrases are separated on semicolons; commas are preserved because they often
join modifiers within a single cue. Ambiguous descriptions are kept. The tool
never edits the source file and writes a row-level audit CSV alongside output.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


VISUAL_SIGNAL = re.compile(
    r"\b(face|facial|expression|expressions|smil(?:e|ing)|frown|"
    r"brow|eyebrow|eyes?|gaze|look(?:ing)?|tear(?:s|ful)?|cry(?:ing)?|"
    r"laugh(?:ing)?|mouth|lip|gesture|gestur(?:e|es|ing)|body language|"
    r"posture|demeanor|movement|movements|姿态|表情|眼神|目光|微笑|皱眉|"
    r"哭|流泪|手势|动作|身体语言)\b",
    re.IGNORECASE,
)
VISUAL_AFFECT = re.compile(
    r"\b(serious|focused|relaxed|neutral|calm|composed|tense|angry|anger|"
    r"sad|sadness|happy|happ(?:y|iness)|joy|excited|excitement|surpris(?:ed|e)|"
    r"fear|fearful|anxious|anxiety|worried|worry|confident|confidence|"
    r"frustrat(?:ed|ion)|disgust(?:ed)?|curious|concern(?:ed)?|"
    r"distress(?:ed)?|embarrass(?:ed|ment)|disappoint(?:ed|ment)|"
    r"determined|hesitant|uncertain|bored|amused|pleased|satisfied|"
    r"agitated|disdain|contempt|attentive|engaged|withdrawn|approachable|"
    r"friendly|hostile|expressionless|stoic|积极|消极|严肃|专注|放松|平静|"
    r"紧张|愤怒|悲伤|开心|惊讶|害怕|焦虑|担心|自信|沮丧|厌恶|好奇|担忧|"
    r"痛苦|尴尬|失望|坚定|犹豫|不确定|无聊|愉快|满意|激动|轻蔑|友好)\b",
    re.IGNORECASE,
)
VISUAL_CONTEXT_ONLY = re.compile(
    r"\b(formal|professional|hospital|office|classroom|room|setting|"
    r"background|environment|indoor|outdoor|scene|location|uniform|attire|"
    r"clothing|clothes|dress|shirt|suit|wearing|hairstyle|hair color|"
    r"young|elderly|old|middle-aged|man|woman|male|female|person|speaker|"
    r"individual|camera|screen|lighting|quality|resolution)\b",
    re.IGNORECASE,
)
VISUAL_IDENTITY_ONLY = re.compile(
    r"^\s*(?:(?:a|an|the)\s+)?(?:young\s+|elderly\s+|old\s+|middle-aged\s+)?"
    r"(?:man|woman|male|female|person|speaker|individual|boy|girl)"
    r"(?:\s+(?:in|wearing|with)\b.*)?\s*[.!?]*\s*$",
    re.IGNORECASE,
)

AUDIO_SIGNAL = re.compile(
    r"\b(voice|tone|pitch|intonation|inflection|cadence|rhythm|pace|speed|"
    r"rate|delivery|speech|speaking|pronunciation|volume|loud(?:ly|ness)?|"
    r"soft(?:ly)?|quiet(?:ly)?|trembl(?:e|es|ed|ing)|shak(?:e|y|ing)|"
    r"hesitat(?:e|es|ed|ion|ing)|pause|pauses|breath(?:ing)?|sigh(?:s|ed|ing)?|"
    r"cry(?:ing)?|laugh(?:ing)?|stutter(?:s|ed|ing)?|strained|strained voice|"
    r"monoton(?:e|ous)|raspy|hoarse|quiver(?:s|ed|ing)?|wavering|"
    r"声音|语气|音调|语调|节奏|语速|音量|颤抖|犹豫|停顿|呼吸|叹气|哭|笑|"
    r"沙哑|单调|哽咽)\b",
    re.IGNORECASE,
)
AUDIO_AFFECT = re.compile(
    r"\b(anger|angry|frustrat(?:ed|ion)|sad(?:ness)?|happy|joy|excite(?:d|ment)|"
    r"anxious|anxiety|worried|worry|fear(?:ful)?|tense|tension|aggress(?:ive|ion)|"
    r"urgent|urgency|confiden(?:t|ce)|calm|sooth(?:ing|e)|irritat(?:ed|ion)|"
    r"disgust(?:ed)?|surpris(?:ed|e)|hesitant|uncertain|nervous|distress(?:ed)?|"
    r"passionate|enthusiastic|authoritative|reassuring|sarcastic|sincere|"
    r"bored|monotonous|detached|emotion(?:al|ally)|affect|positive|negative|"
    r"愤怒|生气|沮丧|悲伤|开心|喜悦|兴奋|焦虑|担心|恐惧|紧张|急切|自信|"
    r"平静|烦躁|厌恶|惊讶|犹豫|不确定|紧张|痛苦|热情|积极|消极)\b",
    re.IGNORECASE,
)
AUDIO_TECHNICAL_ONLY = re.compile(
    r"\b(audio|recording|sound|microphone|mic|background|noise|static|"
    r"quality|poor quality|low quality|muffled|distorted|unclear|clear audio|"
    r"echo|reverb|volume level|music|music background|male|female|man|woman|"
    r"speaker|accent|language|chinese|english)\b",
    re.IGNORECASE,
)
AUDIO_IDENTITY_ONLY = re.compile(
    r"^\s*(?:(?:a|an|the)\s+)?(?:(?:male|female|man|woman|young|elderly)\s+)?"
    r"(?:voice|speaker)(?:\s+of\s+(?:a\s+)?(?:man|woman|male|female))?\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def split_cues(value: str) -> list[str]:
    return [part.strip() for part in re.split(r"[;；]+", value or "") if part.strip()]


def keep_visual(cue: str) -> bool:
    if VISUAL_SIGNAL.search(cue) or VISUAL_AFFECT.search(cue):
        return True
    if VISUAL_IDENTITY_ONLY.fullmatch(cue):
        return False
    if VISUAL_CONTEXT_ONLY.search(cue):
        return False
    # A scene/appearance statement without observable affective behavior is
    # not a useful emotion cue. Ambiguous remaining phrases are retained.
    return True


def keep_audio(cue: str) -> bool:
    if AUDIO_IDENTITY_ONLY.fullmatch(cue):
        return False
    if AUDIO_SIGNAL.search(cue) or AUDIO_AFFECT.search(cue):
        return not bool(re.search(
            r"\b(poor|low|bad|unclear|muffled|distorted)\s+(?:audio|recording|sound)\s+quality\b",
            cue, re.IGNORECASE))
    if AUDIO_TECHNICAL_ONLY.search(cue):
        return False
    # Keep ambiguous text conservatively for manual review.
    return True


def filter_column(value: str, predicate) -> tuple[str, str]:
    kept, removed = [], []
    for cue in split_cues(value):
        (kept if predicate(cue) else removed).append(cue)
    return "; ".join(kept), "; ".join(removed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audit", type=Path, default=None,
                        help="audit CSV path (default: OUTPUT.audit.csv)")
    args = parser.parse_args()
    audit_path = args.audit or args.output.with_name(args.output.stem + ".audit.csv")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    stats = {"rows": 0, "visual_kept": 0, "visual_removed": 0,
             "audio_kept": 0, "audio_removed": 0}

    with args.input.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        required = {"name", "visual_cues", "audio_cues"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must include columns {sorted(required)}; got {reader.fieldnames}")
        with args.output.open("w", encoding="utf-8-sig", newline="") as dst, \
                audit_path.open("w", encoding="utf-8-sig", newline="") as audit:
            writer = csv.DictWriter(dst, fieldnames=["name", "visual_cues", "audio_cues"])
            writer.writeheader()
            audit_writer = csv.DictWriter(audit, fieldnames=[
                "name", "original_visual_cues", "filtered_visual_cues", "removed_visual_cues",
                "original_audio_cues", "filtered_audio_cues", "removed_audio_cues",
            ])
            audit_writer.writeheader()
            for row in reader:
                visual, removed_visual = filter_column(row.get("visual_cues", ""), keep_visual)
                audio, removed_audio = filter_column(row.get("audio_cues", ""), keep_audio)
                writer.writerow({"name": row["name"], "visual_cues": visual, "audio_cues": audio})
                audit_writer.writerow({
                    "name": row["name"],
                    "original_visual_cues": row.get("visual_cues", ""),
                    "filtered_visual_cues": visual,
                    "removed_visual_cues": removed_visual,
                    "original_audio_cues": row.get("audio_cues", ""),
                    "filtered_audio_cues": audio,
                    "removed_audio_cues": removed_audio,
                })
                stats["rows"] += 1
                stats["visual_kept"] += len(split_cues(visual))
                stats["visual_removed"] += len(split_cues(removed_visual))
                stats["audio_kept"] += len(split_cues(audio))
                stats["audio_removed"] += len(split_cues(removed_audio))

    print(f"Filtered {stats['rows']} rows")
    print(f"Visual cue segments: kept={stats['visual_kept']} removed={stats['visual_removed']}")
    print(f"Audio cue segments: kept={stats['audio_kept']} removed={stats['audio_removed']}")
    print(f"Output: {args.output}")
    print(f"Audit: {audit_path}")


if __name__ == "__main__":
    main()
