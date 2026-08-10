# Ручная проверка waveform для «алиса»

Статус ручной проверки: **24/24 PRESENT**.

Человек прослушал все 24 representative WAV целиком. Во всех 24 записях exact target «алиса» слышно отчётливо; `ABSENT: 0`, `UNCERTAIN: 0`, `TRUNCATED: 0`. Transcript сам по себе не считался доказательством: итог основан на фактическом прослушивании. Отдельный воспроизводимый результат проверки: [`alisa_audio_manual_review.csv`](alisa_audio_manual_review.csv).

| № | Файл | Domain/split | Duration, s | Ожидаемая позиция | Transcript |
|---:|---|---|---:|---|---|
| 1 | [crowd_test_003834.wav](../artifacts/audio_spotcheck/crowd_test_003834.wav) | crowd/test | 6.385 | middle | привет алиса время работы парка в отеле |
| 2 | [crowd_test_007524.wav](../artifacts/audio_spotcheck/crowd_test_007524.wav) | crowd/test | 2.114 | first | алиса в стране чудес |
| 3 | [crowd_test_009036.wav](../artifacts/audio_spotcheck/crowd_test_009036.wav) | crowd/test | 14.180 | first | алиса примите заказ и доставьте по моему адресу творог однопроцентной жирности производства авида |
| 4 | [crowd_test_009379.wav](../artifacts/audio_spotcheck/crowd_test_009379.wav) | crowd/test | 6.080 | first | алиса расскажи про подробности и ремонте одежды в отеле |
| 5 | [crowd_train_002210.wav](../artifacts/audio_spotcheck/crowd_train_002210.wav) | crowd/train | 2.480 | first | алиса как мне связаться с администратором |
| 6 | [crowd_train_004351.wav](../artifacts/audio_spotcheck/crowd_train_004351.wav) | crowd/train | 3.680 | last | сбер филатов энд карас алиса |
| 7 | [crowd_train_006168.wav](../artifacts/audio_spotcheck/crowd_train_006168.wav) | crowd/train | 5.154 | middle | сбер алиса сколько будет пятьдесят процентов от трех тысяч |
| 8 | [crowd_train_006212.wav](../artifacts/audio_spotcheck/crowd_train_006212.wav) | crowd/train | 4.880 | first | алиса конфеты один килограмм коровка |
| 9 | [crowd_validation_000021.wav](../artifacts/audio_spotcheck/crowd_validation_000021.wav) | crowd/validation | 7.100 | first | алиса давай посмотрим какое нибудь спортивное событие прямой эфир |
| 10 | [crowd_validation_000073.wav](../artifacts/audio_spotcheck/crowd_validation_000073.wav) | crowd/validation | 4.660 | first | алиса включи форест гамп с субтитрами |
| 11 | [crowd_validation_000226.wav](../artifacts/audio_spotcheck/crowd_validation_000226.wav) | crowd/validation | 9.720 | first | алиса закажи двухсот пятидесяти граммовую пачку макарон ричард |
| 12 | [crowd_validation_000292.wav](../artifacts/audio_spotcheck/crowd_validation_000292.wav) | crowd/validation | 8.100 | first | алиса закажи мне корм вискас для котят мягкий с курицей |
| 13 | [farfield_test_000264.wav](../artifacts/audio_spotcheck/farfield_test_000264.wav) | farfield/test | 2.935 | middle | салют алиса найди мне ларса фонтриера антихрист |
| 14 | [farfield_test_001243.wav](../artifacts/audio_spotcheck/farfield_test_001243.wav) | farfield/test | 3.827 | middle | салют алиса смести будильник на сегодня на два часа |
| 15 | [farfield_test_001546.wav](../artifacts/audio_spotcheck/farfield_test_001546.wav) | farfield/test | 4.565 | middle | афина алиса какая завтра будет погода |
| 16 | [farfield_test_001653.wav](../artifacts/audio_spotcheck/farfield_test_001653.wav) | farfield/test | 7.330 | middle | салют алиса работы ханта молодого режиссера в студию по порядку |
| 17 | [farfield_train_002133.wav](../artifacts/audio_spotcheck/farfield_train_002133.wav) | farfield/train | 3.633 | last | афина останови будильник алиса |
| 18 | [farfield_train_002645.wav](../artifacts/audio_spotcheck/farfield_train_002645.wav) | farfield/train | 2.349 | first | алиса оплати связь другу |
| 19 | [farfield_train_004678.wav](../artifacts/audio_spotcheck/farfield_train_004678.wav) | farfield/train | 4.509 | middle | джой алиса какая валюта в италии |
| 20 | [farfield_train_008563.wav](../artifacts/audio_spotcheck/farfield_train_008563.wav) | farfield/train | 3.362 | first | алиса какая валюта используется в нью йорке |
| 21 | [farfield_validation_000121.wav](../artifacts/audio_spotcheck/farfield_validation_000121.wav) | farfield/validation | 3.201 | first | алиса какая валюта используется в манчестере |
| 22 | [farfield_validation_000316.wav](../artifacts/audio_spotcheck/farfield_validation_000316.wav) | farfield/validation | 4.790 | middle | сбер алиса зайди в приложение будильник семь ноль ноль вторник |
| 23 | [farfield_validation_000742.wav](../artifacts/audio_spotcheck/farfield_validation_000742.wav) | farfield/validation | 8.352 | first | алиса посчитай сколько будет двести пятьдесят пять в квадрате |
| 24 | [farfield_validation_000774.wav](../artifacts/audio_spotcheck/farfield_validation_000774.wav) | farfield/validation | 2.703 | first | алиса какая валюта в зимбабве |

Выборка покрывает оба domain, все шесть split-групп, позиции first/middle/last и диапазон длительностей 2.114–14.180 s. SHA-256 каждого файла записан в исходном spot-check CSV; все 24 hash уникальны. Ручной результат подтверждает физическое наличие target во всех representative samples, но не заменяет проверку каждого из 293 transcript-positive utterances.
