#!/usr/bin/env python3
"""Render the Phase 2 Golos farfield keyword-selection audit report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECOMMENDED_TOKEN = "салют"
TOP_FIVE = ("салют", "афина", "включи", "найди", "джой")

TOP20_NOTES = {
    "джой": "Очень частое имя ассистента; 1 слог и 99.01% occurrences в начале.",
    "сбер": "Очень частый бренд-токен; 1 слог/кластер согласных, 98.43% в начале.",
    "афина": "3 слога, много данных и контекстов; имя собственное, 98.99% в начале.",
    "салют": "2 слога, самостоятельное слово/инвокация; 98.95% в начале, но фразы разнообразны.",
    "включи": "Лучший command-token; 466 utt, 71.24% на index=1, ниже желаемых 500.",
    "знаешь": "Сильный template shortcut: 93.91% в конце, контекст «ты | EOS» = 92.89%.",
    "найди": "Разнообразные объекты; 328 utt, 73.17% на index=1, ниже 500.",
    "канал": "Контексты разнообразны, но только 14 test utt и тематический TV bias.",
    "фильм": "Разные фразы, но односложный токен и movie-domain bias.",
    "валюта": "3 слога; 19.69% immediate-context «какая | в», заметный шаблон geography/finance.",
    "карты": "Падежная форма; banking bias и почти половина occurrences в конце.",
    "карту": "Падежная форма; banking/action templates, только 9 test utt.",
    "карте": "Падежная форма; 52.26% в конце и только 7 test utt.",
    "рублей": "Почти всегда числовой/денежный контекст; высокий shortcut risk.",
    "деньги": "2 слога, но узкий financial domain и только 16 validation / 16 test utt.",
    "хочу": "Частая conversational frame; 54.07% на index=1, семантически слабый pseudo-wake-word.",
    "набери": "Непригоден: 5/2/197 train/validation/test utt и 99.51% на index=1.",
    "виды": "84.34% occurrences на index=2; question-template shortcut.",
    "переведи": "4 слога и хорошие контексты, но 195 utt и financial-transfer bias.",
    "день": "Односложное общеупотребительное слово; мало test (4) и высокий confusable risk.",
}

MANDATORY_ASSESSMENTS = {
    "привет": "Присутствует, но 39 utt (33/3/3) статистически недостаточно.",
    "включи": "Присутствует; лучший обычный command-token, но 466 utt чуть ниже preferred ≥500.",
    "поставь": "Присутствует, но 121 utt и только 3 validation / 7 test.",
}

TOP_FIVE_ASSESSMENTS = {
    "салют": (
        "Очень высокая: это самостоятельное русское слово и фактическая инвокация ассистента.",
        "Высокий positional risk: 98.95% occurrences в начале; exact-context concentration низкая.",
        "Высокая при position-matched negatives: 2 слога, много positives во всех official splits.",
    ),
    "афина": (
        "Высокая: трёхсложное имя хорошо работает как wake phrase.",
        "Высокий positional risk: 98.99% в начале; дополнительный caveat — имя собственное.",
        "Высокая акустически и статистически, но менее нейтральный русский lexical target.",
    ),
    "включи": (
        "Средняя: естественная команда, а не имя; подходит как pseudo-keyword.",
        "Средне-высокий: 71.24% на index=1 и 95.49% first-or-after-assistant.",
        "Хорошая, но 386 TRAIN и всего 466 total utt — немного ниже целевого масштаба.",
    ),
    "найди": (
        "Средняя: отчётливый двухсложный command-token.",
        "Средне-высокий: 73.17% на index=1; объекты фраз разнообразны.",
        "Приемлемая как secondary control, но 259 TRAIN заметно слабее primary candidates.",
    ),
    "джой": (
        "Высокая семантически: имя ассистента, но всего один слог.",
        "Высокий positional risk: 99.01% в начале; короткая форма повышает acoustic-confusable risk.",
        "Статистически сильная, акустически менее чистая, чем 2–3-сложные варианты.",
    ),
}


def f(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def pct(value: float) -> str:
    return f"{value:.2f}%"


def markdown_table(headers: list[str], rows: list[list[object]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        escaped = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(escaped) + " |")
    return lines


def build_report(data: dict) -> str:
    audit = data["audit"]
    tokens = {row["token"]: row for row in data["tokens"]}
    top20 = [row for row in data["top_eligible_by_positive_utterances"][:20]]
    observed_top20 = [row["token"] for row in top20]
    if observed_top20 != list(TOP20_NOTES):
        raise RuntimeError(
            "Filtered top-20 changed; review notes before publishing: "
            + ", ".join(observed_top20)
        )
    if any(token not in tokens for token in TOP_FIVE):
        raise RuntimeError("A preselected TOP-5 token is absent from the computed metrics")

    selected = tokens[RECOMMENDED_TOKEN]
    lines: list[str] = [
        "# Phase 2 keyword-selection audit — Golos farfield",
        "",
        "**VERDICT: SELECT `салют` as the single primary controlled KWS target.**",
        "",
        (
            "Исходный target `алиса` не удалён и не переопределён: его Phase 0/1 результаты "
            "сохраняются как low-resource case study. Этот аудит не создаёт splits, не открывает "
            "audio и не обучает модель."
        ),
        "",
        "## Короткий вывод",
        "",
        (
            f"`салют` найден в **{selected['positive_utterances']} utterances** "
            f"({selected['total_occurrences']} exact-token occurrences; "
            f"{f(selected['positive_audio_hours'], 6)} h full-utterance audio). "
            f"Official split coverage по utterances: **{selected['train_utterances']} TRAIN / "
            f"{selected['validation_utterances']} VALIDATION / {selected['test_utterances']} TEST**."
        ),
        "",
        (
            f"Выбор не является простым argmax частоты: `джой`, `сбер` и `афина` встречаются чаще. "
            f"`салют` выбран как более чистый компромисс: 2 слога, самостоятельное русское слово, "
            f"правдоподобная wake-word семантика, {selected['unique_normalized_transcripts']} unique "
            f"normalized transcripts и context diversity {f(selected['context_diversity'], 4)}."
        ),
        "",
        (
            f"Главное ограничение — **position shortcut**: {pct(selected['first_pct'])} occurrences "
            "стоят первыми. Поэтому будущий clean experiment обязан сравнивать их с negatives, "
            "где другие assistant-name tokens также находятся в начале; иначе начало utterance может "
            "стать ложным shortcut. Это требование к будущему design, а не новый split в этом аудите."
        ),
        "",
        "## Scope и источники",
        "",
        (
            f"Metadata-only inventory: `{audit['source']}` at pinned revision "
            f"`{audit['revision']}`. Прочитаны только три official JSONL:"
        ),
        "",
    ]

    source_rows = []
    for split in ("train", "validation", "test"):
        file_info = audit["files"][split]
        source_rows.append(
            [
                split,
                f"`{file_info['path']}`",
                file_info["rows"],
                f(file_info["duration_hours"], 6),
                file_info["empty_normalized_transcripts"],
                f"`{file_info['sha256']}`",
            ]
        )
    lines.extend(
        markdown_table(
            ["official split", "local metadata", "utterances", "hours", "empty tx", "SHA-256"],
            source_rows,
        )
    )
    lines.extend(
        [
            "",
            (
                f"Итого: **{audit['total_utterances']} utterances**, "
                f"**{f(audit['total_audio_hours'], 6)} h**, "
                f"{audit['unique_normalized_transcripts']} non-empty unique normalized transcripts, "
                f"{audit['unique_tokens']} unique exact tokens. В `test` есть одна 0.1 s строка "
                "`farfield:test:848` с `transcription=null`; она входит в corpus total, но не может "
                "входить в token statistics."
            ),
            "",
            (
                "`test` здесь означает только metadata-файл official Golos split и используется "
                "для оценки наличия будущих examples. Старые custom final/FA/confusable manifests, "
                "waveforms и model outputs не открывались."
            ),
            "",
            "## Метод",
            "",
            "- Normalization: Unicode NFKC → lowercase → Unicode punctuation to spaces → collapse whitespace. Lemmatization не применяется.",
            "",
            "- Exact token — полное совпадение одного whitespace token после normalization; формы `карта`, `карты`, `карту` считаются разными.",
            "",
            "- `total_occurrences` считает все вхождения; `positive_utterances` считает utterance один раз. Split counts доступны и как occurrences, и как utterances в CSV.",
            "",
            "- Position — occurrence-level exclusive `first/middle/last`; однословный transcript относится к `first`, чтобы проценты суммировались до 100%.",
            "",
            "- Positive audio hours — сумма metadata duration каждого positive utterance один раз; это длительность полных clips, не длительность самого keyword.",
            "",
            "- Context diversity = `unique_normalized_transcripts / positive_utterances`. Дополнительно CSV содержит immediate-neighbor diversity и dominant position/context diagnostics.",
            "",
            "- Число слогов — простая орфографическая оценка по количеству русских гласных; это ranking aid, не фонетическая разметка.",
            "",
            (
                f"- Для всех **{audit['unique_tokens']}** normalized exact tokens метрики записаны в "
                "`reports/keyword_candidates.csv`. После явного lexical filter остаётся "
                f"{audit['eligible_tokens']} tokens; редкие tokens сохранены в CSV, но top-20 "
                "ранжирован по positive utterances после filter."
            ),
            "",
            "### Lexical filter",
            "",
            (
                "Rejected: one-character tokens; non-Cyrillic/digit/metadata artifacts; explicit "
                "numbers; curated Russian function words, prepositions, conjunctions, particles, "
                "pronouns and corpus-functional polite/modal forms; tokens ≤3 characters. "
                "Assistant names не отфильтрованы, поскольку они являются валидными pseudo-wake-word candidates."
            ),
            "",
            "## Top-20 после lexical filter",
            "",
            (
                "`total/train/validation/test` ниже — **exact-token occurrences**. `utt` — число "
                "positive utterances; hours суммируют их полную duration."
            ),
            "",
        ]
    )

    top20_rows = []
    for row in top20:
        top20_rows.append(
            [
                row["token"],
                row["total_occurrences"],
                row["positive_utterances"],
                row["train_occurrences"],
                row["validation_occurrences"],
                row["test_occurrences"],
                f(row["positive_audio_hours"], 4),
                row["unique_normalized_transcripts"],
                f(row["context_diversity"], 3),
                f(row["first_pct"], 1),
                f(row["middle_pct"], 1),
                f(row["last_pct"], 1),
                TOP20_NOTES[row["token"]],
            ]
        )
    lines.extend(
        markdown_table(
            [
                "token",
                "total",
                "utt",
                "train",
                "validation",
                "test",
                "positive_hours",
                "unique_transcripts",
                "context_diversity",
                "first_pct",
                "middle_pct",
                "last_pct",
                "notes",
            ],
            top20_rows,
        )
    )

    lines.extend(["", "## Обязательная проверка заданных слов", ""])
    mandatory_rows = []
    for token in ("привет", "включи", "поставь"):
        row = tokens[token]
        mandatory_rows.append(
            [
                token,
                row["total_occurrences"],
                row["positive_utterances"],
                f"{row['train_utterances']} / {row['validation_utterances']} / {row['test_utterances']}",
                f(row["positive_audio_hours"], 4),
                f(row["median_utterance_duration_seconds"], 3),
                f(row["context_diversity"], 3),
                f"{f(row['first_pct'], 1)} / {f(row['middle_pct'], 1)} / {f(row['last_pct'], 1)}",
                MANDATORY_ASSESSMENTS[token],
            ]
        )
    lines.extend(
        markdown_table(
            [
                "token",
                "occurrences",
                "utterances",
                "TRAIN / VAL / TEST utt",
                "hours",
                "median s",
                "diversity",
                "first / middle / last %",
                "assessment",
            ],
            mandatory_rows,
        )
    )

    lines.extend(
        [
            "",
            "Итого: все три слова реально присутствуют. `включи` — единственный из них, близкий к preferred scale; `привет` и `поставь` не дают устойчивых validation/test размеров.",
            "",
            "## TOP-5 и trade-offs",
            "",
        ]
    )
    top5_rows = []
    for rank, token in enumerate(TOP_FIVE, 1):
        row = tokens[token]
        pseudo, shortcut, clean = TOP_FIVE_ASSESSMENTS[token]
        top5_rows.append(
            [
                rank,
                token,
                row["positive_utterances"],
                row["train_utterances"],
                row["validation_utterances"],
                row["test_utterances"],
                row["syllables"],
                pseudo,
                shortcut,
                clean,
            ]
        )
    lines.extend(
        markdown_table(
            [
                "rank",
                "token",
                "total utt",
                "expected TRAIN",
                "VAL",
                "TEST",
                "syllables",
                "pseudo-wake-word",
                "position/template risk",
                "clean KWS suitability",
            ],
            top5_rows,
        )
    )

    lines.extend(
        [
            "",
            "### Почему финально `салют`",
            "",
            (
                f"1. Масштаб достаточен для controlled experiment: {selected['train_utterances']} "
                f"expected official TRAIN positives и не маленькие {selected['validation_utterances']} / "
                f"{selected['test_utterances']} validation/test pools."
            ),
            "",
            "2. Два слога и самостоятельная lexical form лучше соответствуют компактному keyword, чем односложные `джой`/`сбер`; при этом это не просто самое частое слово.",
            "",
            (
                f"3. Phrase diversity высокая: {selected['unique_normalized_transcripts']} unique transcripts "
                f"из {selected['positive_utterances']} positive utterances (ratio "
                f"{f(selected['context_diversity'], 4)}). Самый частый exact transcript — "
                f"`{selected['dominant_transcript']}` — встречается лишь "
                f"{selected['dominant_transcript_count']} раз ({pct(selected['dominant_transcript_pct'])}); "
                f"самый частый immediate context — {pct(selected['dominant_neighbor_context_pct'])}."
            ),
            "",
            "4. Semantics естественна для wake word: `салют` — обычное русское слово и одновременно invocation-style token. `афина` статистически сильнее, но это имя собственное; `включи` разнообразнее по позиции, но имеет только 466 positives.",
            "",
            "### Обязательный control для будущей проверки",
            "",
            (
                "Почти все `салют` стоят в начале, поэтому clean KWS claim возможен только если "
                "ordinary negatives сохраняют тот же farfield domain и включают много utterances, "
                "начинающихся с `джой`, `сбер`, `афина` и других invocation tokens. Иначе модель "
                "может использовать utterance-boundary/template cues. Этот аудит не создаёт такие "
                "splits и не фиксирует threshold."
            ),
            "",
            "## Ограничения",
            "",
            "- Это transcript/metadata audit, а не human audio verification для нового target; физическое произношение `салют` в waveform здесь не проверялось.",
            "",
            "- Positive hours — full-utterance duration, а не isolated keyword duration.",
            "",
            "- Exact transcript diversity может переоценивать structural diversity, если один prompt template меняет только entity. Поэтому дополнительно проверены position и immediate-neighbor concentration, но полного template parser нет.",
            "",
            "- Official splits заметно различаются по некоторым intents (`набери`: 5/2/197 utterances); наличие большого total не гарантирует usable TRAIN/VALIDATION coverage.",
            "",
            "- В доступном metadata нет надёжных speaker/session IDs, поэтому speaker/session diversity и disjointness этим аудитом не установлены.",
            "",
            "- Morphological variants не объединялись; решение относится только к exact normalized token `салют`.",
            "",
            "## Статус после аудита",
            "",
            "**Primary controlled KWS keyword: `салют`.**",
            "",
            "**Low-resource case study remains: `алиса`.**",
            "",
            "Новые dataset splits, augmentation, frontend, feature extraction и model training не выполнялись.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "keyword_selection_audit.md",
    )
    args = parser.parse_args()
    data = json.loads(args.analysis.read_text(encoding="utf-8"))
    report = build_report(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output} ({len(report.splitlines())} lines)")


if __name__ == "__main__":
    main()
