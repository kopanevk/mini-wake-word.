#!/usr/bin/env python3
"""Compute a metadata-only exact-token audit for Golos farfield.

The script deliberately reads only the three official farfield JSONL metadata
files.  It never opens audio and it never reads the frozen Phase 1 manifests.
Its JSON output is an intermediate input for the Phase 2 Markdown/CSV builders.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "golos"
SPLITS = ("train", "validation", "test")
EXPECTED_ROWS = {"train": 9570, "validation": 933, "test": 1916}
EXPECTED_SOURCE = "bond005/sberdevices_golos_100h_farfield"
EXPECTED_REVISION = "c93949f7140beef4adc404e7b54841e957f81c54"
RUSSIAN_TOKEN = re.compile(r"^[а-яё]+$")
RUSSIAN_VOWELS = frozenset("аеёиоуыэюя")
ASSISTANT_NAMES = frozenset({"алекса", "алиса", "афина", "джой", "маруся", "салют", "сбер", "сири", "гугл"})
MANDATORY_TOKENS = ("привет", "включи", "поставь")

# The filter is intentionally explicit and auditable rather than dependent on
# an external NLP package.  It removes closed-class/function words and short
# grammatical forms that are unsuitable as controlled KWS targets.
FUNCTION_WORDS = frozenset(
    """
    а без более бы был была были было быть в вам вами вас ваш ваша ваше ваши
    ведь весь во вот все всего всей всем всеми всему всех вы где да даже для до
    его ее её ей ею если есть еще ещё же за здесь и из из-за или им ими их к
    как какая какие каким какими каких какое какой каком какую когда кого кому
    которая которого которой котором которому которые который которую которых
    кто ли либо меня мне мной мною мой моя моё мои мы на над надо наш наша наше наши
    не него нее неё ней нем нём нет ни них но ну о об обо он она они оно от по
    под подо при про с со собой собою так такая такие таким такими таких такое
    такой таком такую там те тебе тебя тем теми то тобой тобою того тоже той
    только том тому тот ту ты у уже через около после перед между вокруг чем чего чей чья чьё чьи что чтобы эта эти
    этим этими этих это этого этой этом этому этот эту моей моему мою моих я
    сколько почему зачем отчего куда откуда
    """.split()
)

# Open-class-looking forms that act almost entirely as grammatical/polite
# scaffolding in this command corpus and make poor controlled keyword targets.
CORPUS_FUNCTIONAL_FORMS = frozenset(
    """
    пожалуйста можно могу можешь можете можем может могут будет будут буду
    будем будешь хотите хочешь хотим
    """.split()
)

NUMBER_WORDS = frozenset(
    """
    ноль нуль один одна одно одни два две три четыре пять шесть семь восемь
    девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать
    шестнадцать семнадцать восемнадцать девятнадцать двадцать тридцать сорок
    пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста
    четыреста пятьсот шестьсот семьсот восемьсот девятьсот тысяча тысячи тысяч
    миллион миллиона миллионов миллиард миллиарда миллиардов первый первая
    первое первые второго второй вторая второе третьего третий третья третье
    четвертый четвёртый четвертая четвёртая четвертое четвёртое пятый пятая
    шестой шестая седьмой седьмая восьмой восьмая девятый девятая десятый
    десятая раз раза
    """.split()
)

ARTIFACT_TOKENS = frozenset(
    {
        "аа",
        "ааа",
        "мм",
        "ммм",
        "ээ",
        "эээ",
        "unknown",
        "unk",
        "sil",
        "spn",
    }
)


def normalize_text(text: str | None) -> str:
    """Match the Phase 0 normalization: NFKC, lowercase, punctuation -> spaces."""
    if text is None:
        return ""
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in normalized
    )
    return " ".join(normalized.split())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantile(values: list[float], probability: float) -> float | None:
    """Linear type-7 quantile, matching the project's Phase 0 audit."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def syllable_count(token: str) -> int:
    return sum(char in RUSSIAN_VOWELS for char in token)


def rejection_reasons(token: str) -> list[str]:
    reasons: list[str] = []
    if len(token) == 1:
        reasons.append("one_character")
    if not RUSSIAN_TOKEN.fullmatch(token):
        reasons.append("non_cyrillic_or_metadata_artifact")
    if token in FUNCTION_WORDS:
        reasons.append("function_word")
    if token in CORPUS_FUNCTIONAL_FORMS:
        reasons.append("corpus_functional_form")
    if token in NUMBER_WORDS or any(char.isdigit() for char in token):
        reasons.append("number")
    if token in ARTIFACT_TOKENS:
        reasons.append("speech_or_metadata_artifact")
    if len(token) <= 3:
        reasons.append("too_short_for_controlled_kws")
    if syllable_count(token) == 0:
        reasons.append("no_russian_vowel")
    return sorted(set(reasons))


def new_stats() -> dict:
    return {
        "occurrences": 0,
        "split_occurrences": collections.Counter(),
        "utterances": 0,
        "split_utterances": collections.Counter(),
        "positions": collections.Counter(),
        "position_indices": collections.Counter(),
        "transcripts": set(),
        "transcript_counts": collections.Counter(),
        "durations": [],
        "duration_seconds": 0.0,
        "neighbor_contexts": collections.Counter(),
        "previous_tokens": collections.Counter(),
        "next_tokens": collections.Counter(),
        "after_assistant_occurrences": 0,
        "first_or_after_assistant_occurrences": 0,
        "leading_assistant_utterances": 0,
        "repeated_in_utterance_count": 0,
    }


def load_rows() -> tuple[list[dict], dict]:
    rows: list[dict] = []
    files: dict[str, dict] = {}
    seen_ids: set[str] = set()
    for split in SPLITS:
        path = CACHE / f"farfield_{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing required metadata file: {path}")
        split_rows: list[dict] = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                row = json.loads(line)
                if row.get("source") != EXPECTED_SOURCE:
                    raise ValueError(f"Unexpected source in {path}:{line_number}")
                if row.get("revision") != EXPECTED_REVISION:
                    raise ValueError(f"Unexpected revision in {path}:{line_number}")
                if row.get("domain") != "farfield" or row.get("split") != split:
                    raise ValueError(f"Unexpected domain/split in {path}:{line_number}")
                utterance_id = row.get("utterance_id")
                if not utterance_id or utterance_id in seen_ids:
                    raise ValueError(f"Missing/duplicate utterance_id in {path}:{line_number}")
                seen_ids.add(utterance_id)
                duration = float(row.get("duration", 0.0))
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"Invalid duration in {path}:{line_number}")
                normalized = normalize_text(row.get("transcription"))
                row = {
                    "utterance_id": utterance_id,
                    "split": split,
                    "duration": duration,
                    "normalized_transcription": normalized,
                    "tokens": normalized.split(),
                }
                split_rows.append(row)
        if len(split_rows) != EXPECTED_ROWS[split]:
            raise ValueError(
                f"{path} has {len(split_rows)} rows; expected {EXPECTED_ROWS[split]}"
            )
        rows.extend(split_rows)
        files[split] = {
            "path": str(path.relative_to(ROOT)),
            "rows": len(split_rows),
            "sha256": sha256(path),
            "duration_hours": sum(row["duration"] for row in split_rows) / 3600.0,
            "empty_normalized_transcripts": sum(
                not row["normalized_transcription"] for row in split_rows
            ),
        }
    return rows, files


def analyze(rows: list[dict], files: dict) -> dict:
    token_stats: dict[str, dict] = collections.defaultdict(new_stats)
    split_hours = collections.Counter()
    normalized_transcripts = set()

    for row in rows:
        split = row["split"]
        duration = row["duration"]
        transcript = row["normalized_transcription"]
        row_tokens = row["tokens"]
        split_hours[split] += duration / 3600.0
        if transcript:
            normalized_transcripts.add(transcript)
        row_counts = collections.Counter(row_tokens)

        for token in row_counts:
            stats = token_stats[token]
            stats["utterances"] += 1
            stats["split_utterances"][split] += 1
            stats["transcripts"].add(transcript)
            stats["transcript_counts"][transcript] += 1
            stats["durations"].append(duration)
            stats["duration_seconds"] += duration
            if row_tokens and row_tokens[0] in ASSISTANT_NAMES:
                stats["leading_assistant_utterances"] += 1
            if row_counts[token] > 1:
                stats["repeated_in_utterance_count"] += 1

        for index, token in enumerate(row_tokens):
            stats = token_stats[token]
            stats["occurrences"] += 1
            stats["split_occurrences"][split] += 1
            # Exclusive categories: a one-token utterance is classified as first.
            if index == 0:
                position = "first"
            elif index == len(row_tokens) - 1:
                position = "last"
            else:
                position = "middle"
            stats["positions"][position] += 1
            stats["position_indices"][index] += 1
            previous = row_tokens[index - 1] if index else "<BOS>"
            following = row_tokens[index + 1] if index + 1 < len(row_tokens) else "<EOS>"
            stats["neighbor_contexts"][(previous, following)] += 1
            stats["previous_tokens"][previous] += 1
            stats["next_tokens"][following] += 1
            if previous in ASSISTANT_NAMES:
                stats["after_assistant_occurrences"] += 1
            if index == 0 or previous in ASSISTANT_NAMES:
                stats["first_or_after_assistant_occurrences"] += 1

    records: list[dict] = []
    for token, stats in token_stats.items():
        occurrences = stats["occurrences"]
        utterances = stats["utterances"]
        positions = stats["positions"]
        top_transcript, top_transcript_count = stats["transcript_counts"].most_common(1)[0]
        top_neighbor, top_neighbor_count = stats["neighbor_contexts"].most_common(1)[0]
        top_index, top_index_count = stats["position_indices"].most_common(1)[0]
        top_previous, top_previous_count = stats["previous_tokens"].most_common(1)[0]
        top_next, top_next_count = stats["next_tokens"].most_common(1)[0]
        reasons = rejection_reasons(token)
        syllables = syllable_count(token)
        records.append(
            {
                "token": token,
                "total_occurrences": occurrences,
                "positive_utterances": utterances,
                "train_occurrences": stats["split_occurrences"]["train"],
                "validation_occurrences": stats["split_occurrences"]["validation"],
                "test_occurrences": stats["split_occurrences"]["test"],
                "train_utterances": stats["split_utterances"]["train"],
                "validation_utterances": stats["split_utterances"]["validation"],
                "test_utterances": stats["split_utterances"]["test"],
                "first_count": positions["first"],
                "middle_count": positions["middle"],
                "last_count": positions["last"],
                "first_pct": 100.0 * positions["first"] / occurrences,
                "middle_pct": 100.0 * positions["middle"] / occurrences,
                "last_pct": 100.0 * positions["last"] / occurrences,
                "positive_audio_hours": stats["duration_seconds"] / 3600.0,
                "median_utterance_duration_seconds": statistics.median(stats["durations"]),
                "p25_utterance_duration_seconds": quantile(stats["durations"], 0.25),
                "p75_utterance_duration_seconds": quantile(stats["durations"], 0.75),
                "unique_normalized_transcripts": len(stats["transcripts"]),
                "context_diversity": len(stats["transcripts"]) / utterances,
                "unique_neighbor_contexts": len(stats["neighbor_contexts"]),
                "neighbor_context_diversity": len(stats["neighbor_contexts"]) / occurrences,
                "dominant_transcript": top_transcript,
                "dominant_transcript_count": top_transcript_count,
                "dominant_transcript_pct": 100.0 * top_transcript_count / utterances,
                "dominant_neighbor_context": f"{top_neighbor[0]} | {top_neighbor[1]}",
                "dominant_neighbor_context_count": top_neighbor_count,
                "dominant_neighbor_context_pct": 100.0 * top_neighbor_count / occurrences,
                "dominant_position_index": top_index,
                "dominant_position_index_pct": 100.0 * top_index_count / occurrences,
                "dominant_previous_token": top_previous,
                "dominant_previous_token_pct": 100.0 * top_previous_count / occurrences,
                "dominant_next_token": top_next,
                "dominant_next_token_pct": 100.0 * top_next_count / occurrences,
                "after_assistant_pct": 100.0 * stats["after_assistant_occurrences"] / occurrences,
                "first_or_after_assistant_pct": 100.0
                * stats["first_or_after_assistant_occurrences"]
                / occurrences,
                "leading_assistant_utterance_pct": 100.0
                * stats["leading_assistant_utterances"]
                / utterances,
                "top_position_indices": [
                    {"index": index, "count": count, "pct": 100.0 * count / occurrences}
                    for index, count in stats["position_indices"].most_common(5)
                ],
                "top_previous_tokens": [
                    {"token": value, "count": count, "pct": 100.0 * count / occurrences}
                    for value, count in stats["previous_tokens"].most_common(5)
                ],
                "top_next_tokens": [
                    {"token": value, "count": count, "pct": 100.0 * count / occurrences}
                    for value, count in stats["next_tokens"].most_common(5)
                ],
                "top_neighbor_contexts": [
                    {
                        "previous": context[0],
                        "next": context[1],
                        "count": count,
                        "pct": 100.0 * count / occurrences,
                    }
                    for context, count in stats["neighbor_contexts"].most_common(5)
                ],
                "transcript_examples": sorted(stats["transcripts"])[:5],
                "repeated_in_utterance_count": stats["repeated_in_utterance_count"],
                "syllables": syllables,
                "preferred_syllable_range": 2 <= syllables <= 4,
                "filter_status": "eligible" if not reasons else "rejected",
                "filter_reasons": ";".join(reasons),
            }
        )

    # Stable ordering makes the complete per-token CSV reproducible.
    records.sort(key=lambda item: (-item["positive_utterances"], -item["total_occurrences"], item["token"]))
    eligible_rank = 0
    for record in records:
        if record["filter_status"] == "eligible":
            eligible_rank += 1
            record["frequency_rank_after_filter"] = eligible_rank
        else:
            record["frequency_rank_after_filter"] = None

    by_token = {record["token"]: record for record in records}
    mandatory = {token: by_token.get(token) for token in MANDATORY_TOKENS}
    top_eligible = [record for record in records if record["filter_status"] == "eligible"][:50]

    return {
        "audit": {
            "source": EXPECTED_SOURCE,
            "revision": EXPECTED_REVISION,
            "normalization": "NFKC + lowercase + Unicode punctuation to spaces + collapsed whitespace",
            "position_rule": "exclusive occurrence-level categories; single-token utterances count as first",
            "duration_rule": "sum each positive utterance duration once, even if the token repeats",
            "files": files,
            "total_utterances": len(rows),
            "total_audio_hours": sum(row["duration"] for row in rows) / 3600.0,
            "split_audio_hours": dict(split_hours),
            "unique_normalized_transcripts": len(normalized_transcripts),
            "empty_normalized_transcript_utterances": sum(
                not row["normalized_transcription"] for row in rows
            ),
            "unique_tokens": len(records),
            "eligible_tokens": sum(record["filter_status"] == "eligible" for record in records),
        },
        "mandatory_tokens": mandatory,
        "top_eligible_by_positive_utterances": top_eligible,
        "tokens": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Intermediate JSON output path")
    args = parser.parse_args()
    rows, files = load_rows()
    result = analyze(rows, files)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "utterances": result["audit"]["total_utterances"],
                "tokens": result["audit"]["unique_tokens"],
                "eligible": result["audit"]["eligible_tokens"],
                "mandatory_present": {
                    token: result["mandatory_tokens"][token] is not None
                    for token in MANDATORY_TOKENS
                },
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
