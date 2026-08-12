# Human annotation consistency audit

**STATUS: AWAITING HUMAN RE-ANNOTATION.** Результаты ещё не просмотрены и verdict ещё не вычислен.

## Frozen protocol

До повторной разметки зафиксирована детерминированная псевдослучайная выборка: 10 TRAIN + 10 VALIDATION из 84 LABELED positives. Метод: SHA-256 ranking с namespace `miniwakeword-annotation-consistency-audit-v1-2026-08-11`; затем независимый SHA-256 display order. Selection fingerprint: `899d98781cd0d6390c7e02116bd3feb321eadb7d7a410685ce026837f7399842`.

Исходный CSV только прочитан и не изменён: `reports/alisa_temporal_annotations.csv`; SHA-256 `324cdec0fca687054d4197494f4bd2b66dd80dc82b7b635b2c22e14c56a75339`.

Blind UI не содержит и не показывает существующие `keyword_start_sec`, `keyword_end_sec` или `keyword_duration_sec`. Человек повторно ставит только endpoint кнопкой `SET END`; доступны audio, transcript, split, status и comment.

## Criterion frozen before result

`ANNOTATIONS_OK` iff одновременно:

- median endpoint disagreement ≤ 50 ms;
- p90 endpoint disagreement ≤ 100 ms;
- не более 2 из 20 examples имеют disagreement > 150 ms.

Иначе: `ANNOTATIONS_SUSPECT`.

Primary per-item metric: `abs_delta_end_ms = 1000 × abs(old_end − new_end)`. Planned summary: median, mean, p75, p90, p95, max and counts ≤40/≤60/≤100/>100/>150 ms. Percentiles use linear interpolation at `(N−1)×p`.

Keyword duration — sanity check only. Поскольку blind task повторно размечает только END, comparator вычисляет `new_duration_sanity = new_end − old_start`. Это не независимая повторная разметка START, математически наследует endpoint delta и не участвует в verdict.

## Frozen blind selection

| # | Split | Utterance ID | Transcript |
|---:|---|---|---|
| 1 | TRAIN | `farfield:train:5123` | алиса подскажи пожалуйста какую валюту использует народ в стране эквадор |
| 2 | VALIDATION | `farfield:train:2645` | алиса оплати связь другу |
| 3 | VALIDATION | `farfield:train:8` | алиса найди фильм призрачный гонщик два |
| 4 | VALIDATION | `farfield:train:2263` | салют алиса машина |
| 5 | VALIDATION | `farfield:train:3843` | салют алиса какой рейтинг у сериала хороший доктор |
| 6 | TRAIN | `farfield:train:458` | сбер алиса во сколько начнется дождь |
| 7 | VALIDATION | `farfield:train:8563` | алиса какая валюта используется в нью йорке |
| 8 | VALIDATION | `farfield:train:5336` | джой алиса порекомендуй мне фильмы две тысячи девятнадцатого года |
| 9 | VALIDATION | `farfield:train:390` | салют алиса подскажи пожалуйста курс доллара в россии в альфа |
| 10 | VALIDATION | `farfield:train:7752` | джой алиса поставь таймер на час больше |
| 11 | TRAIN | `farfield:validation:742` | алиса посчитай сколько будет двести пятьдесят пять в квадрате |
| 12 | TRAIN | `farfield:train:5856` | алиса найди мне ларса фон триера антихрист |
| 13 | TRAIN | `farfield:train:8315` | джой алиса на этой неделе будет потепление |
| 14 | TRAIN | `farfield:train:1844` | салют алиса какая валюта в киеве |
| 15 | TRAIN | `farfield:train:672` | афина алиса разбуди меня в семь утра |
| 16 | TRAIN | `farfield:train:8173` | афина алиса найди пожалуйста фильм елки вторая часть |
| 17 | TRAIN | `farfield:train:2133` | афина останови будильник алиса |
| 18 | VALIDATION | `farfield:train:8585` | сбер алиса подскажи пожалуйста курс доллара тайвань |
| 19 | TRAIN | `farfield:validation:916` | джой алиса какая валюта используется в афинах |
| 20 | VALIDATION | `farfield:train:3566` | джой алиса стоит ли смотреть фильм елки последние |

## Next human step

Откройте `artifacts/annotation_audit/index.html`, завершите все 20 blind endpoints и экспортируйте `alisa_annotation_audit_blind.csv`. Затем запустите:

```bash
python3 scripts/compare_annotation_consistency.py /path/to/alisa_annotation_audit_blind.csv
```

До появления human export comparator не запускался; обучение не выполнялось.
