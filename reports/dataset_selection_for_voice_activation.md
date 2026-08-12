# Dataset Selection for Voice Activation

Independent dataset research for MiniWakeWord Phase 2. No model was trained and no project code was changed. Date of verification: **August 2026** — every availability claim below was re-checked live, not taken from a paper.

**Verification legend:** ✅ = I verified this myself from the primary artifact (HTTP response, or the dataset's own metadata files). 📄 = stated by a primary source (official page/paper) but not independently re-measured. ⚠️ = estimate or unverified.

---

# Executive Decision

## `GO_WITH_MOBVOIHOTWORDS` (OpenSLR SLR87). Single dataset. No hybrid needed.

I downloaded MobvoiHotwords' 6 MB metadata archive and audited the actual split files rather than trusting the literature. The result decides the question:

| Property | Old project (`канал` / Golos) | MobvoiHotwords ✅ verified |
|---|---:|---:|
| TRAIN positives | 267 | **43,625** |
| Positive speakers | unknown | **788** (474/78/236) |
| Speaker-disjoint splits | unverifiable | **verified: 0 overlap** |
| Validation negative hours | 3.50 h | **≈32–37 h** |
| Test negative hours | n/a | **≈54–62 h** |
| FA/h resolution (test) | 0.286 | **≈0.017** |
| Far-field | incidental | **1 m / 3 m / 5 m, balanced** |
| Wake phrase | common noun, mid-utterance | **purpose-built device wake word** |
| Availability | — | **HTTP 200, 17.87 GB, no form** |
| License | — | **Apache 2.0** |

One real caveat, stated up front and not hidden: **the Mandarin wake phrases are probably longer than our 605 ms receptive field.** See [605 ms Receptive Field](#the-one-real-red-flag-605-ms-receptive-field). I take the exception deliberately and with justification; it becomes a pre-registered, measured limitation instead of a hidden one.

---

# Requirements Derived From Previous Failures

| # | Past failure | Hard requirement for the new dataset |
|---|---|---|
| R1 | 267 TRAIN positives | ≥5,000 TRAIN positives, ideally ≥10,000 |
| R2 | 3.5 h validation negatives → 0.286 FA/h steps | ≥20 h dev negatives **and** ≥20 h sealed test negatives |
| R3 | No speaker metadata → leakage unverifiable | speaker IDs present **and** splits verifiably disjoint |
| R4 | `канал` vs `телеканал` label contradiction | wake phrase with few lexical embeddings; documented label policy |
| R5 | Common noun, 87% mid-utterance | a genuine device wake phrase |
| R6 | ASR corpus repurposed | corpus purpose-built for wake-word/voice activation |
| R7 | Incidental far-field | controlled microphone distance / noise conditions |
| R8 | Validation reused ~8 times | fresh dev set + a test set that can stay sealed |
| R9 | FA/h over segmented utterances passed off as streaming | explicit statement of what FA/h actually measures |
| R10 | — | usable in a public GitHub portfolio without licence doubt |

---

# Candidate Search

Ten candidates examined. Searched wake-word / hotword / far-field KWS / smart-speaker activation / continuous KWS, not restricted to English.

| Candidate | Primary source | Status Aug 2026 |
|---|---|---|
| MobvoiHotwords (SLR87) | openslr.org/87 | ✅ **AVAILABLE_NOW** |
| Hey Snips DS1 | github.com/sonos/keyword-spotting-research-datasets | ✅ **REQUEST_REQUIRED** |
| Hey Snips DS2 | same repo | ✅ **REQUEST_REQUIRED** |
| MLPerf Tiny Streaming Wakeword | mlcommons.org v1.3 | 📄 AVAILABLE_NOW |
| Speech Commands v2 (Marvin) | Google / arXiv:1804.03209 | 📄 AVAILABLE_NOW |
| HI-MIA (SLR85) | openslr.org/85 | ✅ AVAILABLE_NOW |
| HI-MIA-CW (SLR120) | openslr.org/120 | ✅ AVAILABLE_NOW |
| MSWC | mlcommons.org | 📄 AVAILABLE_NOW |
| Mycroft Precise | MycroftAI (defunct ~2023) | ⚠️ BROKEN/UNCERTAIN |
| **Wake Word Keyword Corpus — Alexa** (new, 22 Mar 2026) | Edge AI Foundation / Model Nova | ⚠️ **BROKEN/UNCERTAIN** |

Live HTTP checks I ran (August 2026):

```
openslr.trmal.net/resources/87/mobvoi_hotword_dataset.tgz            HTTP=200  17,869,366,577 bytes
openslr.trmal.net/resources/87/mobvoi_hotword_dataset_resources.tgz  HTTP=200       6,398,136 bytes
openslr.trmal.net/resources/120/data.tgz                             HTTP=200     550,623,081 bytes
forms.gle/JtmFYM7xK1SaMfZYA  (Hey Snips access form)                 HTTP=200  (live Google Form)
github.com/snipsco/keyword-spotting-research-datasets                HTTP=200  → redirects to sonos/
```

Note: `us.openslr.org` returns a **TLS certificate mismatch** (cert covers `openslr.trmal.net` only). Use the `openslr.trmal.net` mirror; the OpenSLR page lists EU/CN mirrors too.

---

# Candidate Scorecard

Weights (not a blind average), following the stated priority order: wake-word authenticity 14, real positives 14, negative hours/low-FA 14, speaker-disjoint 11, same-model compat 10, label cleanliness 9, far-field 8, availability 8, continuous realism 4, hard negatives 3, licence 3, storage 2.

| Dataset | Wake task /10 | TRAIN pos | Pos spk | Spk-disjoint /10 | Neg hours /10 | Low-FA /10 | Continuous /10 | Far-field /10 | Hard neg /10 | Label clean /10 | 605 ms RF /10 | Same-model /10 | Avail /10 | Licence /10 | Storage /10 | **Overall /100** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MobvoiHotwords** | 10 | **43,625** | 788 | **10** | **10** | **10** | 3 | **10** | 8 | 8 | **5** | 8 | **10** | **10** | 6 | **92** |
| Hey Snips DS1 | 9 | 5,876 | 1,179 | 10 | 7 | 7 | 3 | 3 | 6 | 9 | 9 | 9 | 5 | 4 | 8 | **72** |
| Hey Snips DS2 | 8 | ~54k utt | 1,374 | 10 | 6 | 6 | 3 | 3 | 5 | 8 | 9 | 7 | 5 | 4 | 7 | **66** |
| MLPerf Tiny Marvin | 7 | ~2,000 | ~2k | 6 | 1 | 1 | 8 | 2 | 4 | 7 | 9 | 6 | 8 | 8 | 10 | **51** |
| HI-MIA (SLR85) | 4 | many | 340 | 9 | 1 | 1 | 2 | 10 | 3 | 5 | 5 | 4 | 10 | 10 | 2 | **45** |
| Speech Commands v2 | 2 | ~1,700 | ~2k | 7 | 2 | 2 | 1 | 2 | 3 | 6 | 9 | 5 | 10 | 10 | 10 | **40** |
| MSWC | 1 | varies | many | 6 | 1 | 1 | 0 | 1 | 2 | 5 | 8 | 4 | 9 | 8 | 4 | **30** |
| HI-MIA-CW (SLR120) | — | **0** | 35 | — | — | — | — | 8 | 10 | 8 | — | — | 10 | 9 | 10 | **n/a** (supplement only) |
| Edge AI "Alexa" corpus | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | 3 | ? | ? | **unscorable** |
| Mycroft Precise | 6 | small | few | 2 | 1 | 1 | 1 | 3 | 3 | 5 | 8 | 5 | 2 | 6 | 10 | **28** |

---

# MobvoiHotwords

**Primary sources:** [openslr.org/87](https://www.openslr.org/87/); official Kaldi recipe `egs/mobvoihotwords/v1`; Wang et al., *Wake Word Detection with Streaming Transformers* ([arXiv:2102.04488](https://arxiv.org/abs/2102.04488)).

## Verified facts

- **Wake phrases:** two — `嗨小问` (Hi Xiaowen) and `你好问问` (Nihao Wenwen). 📄 openslr.org/87. The Kaldi metric script defaults to `--wake-word 嗨小问`. ✅
- **Licence: Apache 2.0.** ✅ openslr.org/87. Permissive: commercial use, redistribution and modification all allowed with attribution. No form, no research agreement.
- **Download:** `mobvoi_hotword_dataset.tgz` **17,869,366,577 bytes (16.6 GiB)** + `mobvoi_hotword_dataset_resources.tgz` **6,398,136 bytes**. Both HTTP 200 in Aug 2026. ✅
- **Source:** collected from a commercial Mobvoi smart speaker; 788 subjects, ages 3–65, distances 1/3/5 m, with music/TV noise played during collection; ~220 h of non-keyword data from the same device. 📄 openslr.org/87.

## Split audit — measured directly from the released metadata ✅

I extracted `mobvoi_hotword_dataset_resources.tgz` and parsed all six JSON files:

| File | Utterances | HiXiaowen (`keyword_id` 0) | NihaoWenwen (1) | Negative (−1) | Speakers | Missing speaker ID |
|---|---:|---:|---:|---:|---:|---:|
| `p_train.json` | 43,625 | 21,825 | 21,800 | — | **474** | 0 |
| `p_dev.json` | 7,357 | 3,680 | 3,677 | — | **78** | 0 |
| `p_test.json` | 21,282 | 10,641 | 10,641 | — | **236** | 0 |
| `n_train.json` | 130,967 | — | — | 130,967 | 38 | 110,241 |
| `n_dev.json` | 31,173 | — | — | 31,173 | 6 | 28,468 |
| `n_test.json` | 52,177 | — | — | 52,177 | 11 | 46,055 |

**Speaker-disjointness — verified, not assumed:**

```
positive speakers: train=474  dev=78  test=236  union=788
train ∩ dev = 0      train ∩ test = 0      dev ∩ test = 0
positive speakers ∩ negative speakers = 0
utterance-ID overlap across all six files: 0 pairwise collisions
```

474 + 78 + 236 = 788 exactly reproduces the "788 subjects" figure on the OpenSLR page. **R3 satisfied.** Examples per positive speaker: train min 4 / median 96 / max 144.

Cross-check: the streaming-Transformers paper reports "144 hrs training data with 43,625 out of 174,592 positive examples, and 74 hrs test data with 21,282 out of 73,459 positive examples". 43,625 + 130,967 = 174,592 ✅ and 21,282 + 52,177 = 73,459 ✅ — the published split **is** the official JSON split.

## Far-field and demographic metadata ✅

Positive records carry `distance`, `angle`, `noise_type`, `noise_volume`, `gender`, `age`. Pooled over all 72,264 positives:

- **distance:** 3 m 24,104 / 5 m 24,088 / 1 m 24,072 — near-perfect thirds.
- **angle:** 6 angles 000–180° balanced (~12k each).
- **noise_type:** TV 43,994 / music 28,270.
- **noise_volume:** 15 dB 29,160 / 30 dB 27,924 / 00 dB 15,180.
- **gender:** m 36,978 / f 35,286.
- **age:** min 3, p25 **8**, median **8**, max 65.

**Two findings worth flagging.** First, this is exceptional far-field structure — you can report FRR conditioned on distance and on noise level, which is exactly what a wake-word engineer is asked about. Second, **the corpus is heavily child-skewed: median speaker age 8.** The OpenSLR "ages 3–65" phrasing is true but conceals this. It is a Mobvoi children's-device corpus. Not disqualifying, but it must be stated: results are conditioned on a child-dominant population, and children's speech is more variable, so absolute FRR will be pessimistic relative to an adult-dominant deployment.

Negatives carry only `utt_id`, `speaker_id`, `keyword_id` — **no distance or noise metadata**, and ~84% have no speaker ID.

## Negative hours ⚠️ derived

The JSONs contain no durations. From OpenSLR's "~220 h non-keyword data" over 214,317 negative utterances (≈3.7 s each), and cross-checked against the paper's 144 h train / 74 h test:

| Split | Negative utterances | Negative hours (est.) | 1/T (FA/h step) | 3/T (Poisson 95% upper at 0 FA) |
|---|---:|---:|---:|---:|
| train | 130,967 | ≈120–135 h | — | — |
| **dev** | 31,173 | **≈32–37 h** | ≈0.027–0.031 | ≈0.081–0.094 |
| **test (sealed)** | 52,177 | **≈54–62 h** | ≈0.016–0.019 | ≈0.048–0.056 |

Even the conservative end clears the ≥20 h bar with margin. Exact hours are computable from the WAV headers after download and should be recorded in the Phase-2 protocol. **R2 satisfied.**

## Task authenticity, labels, shortcuts

- **Authenticity 10/10.** Purpose-built device wake phrases; negatives recorded from *the same commercial smart speaker*; matched hardware and environment. This is voice activation, not word classification.
- **Label policy:** `keyword_id` ∈ {0, 1, −1}; negatives are "FREETEXT" (any non-wake-word speech). Clean, explicit, machine-readable. ✅
- **Embedded-keyword risk (R4):** far lower than `канал`/`телеканал`. `你好` (hello) is a common 2-syllable prefix of `你好问问`, but a causal end-anchored detector fires on the phrase *ending*, so a bare `你好` should not trigger. The residual risk is that **both wake phrases end in `问`**, so if you designate only one as target the other becomes a partial-suffix confusable. **Mitigation adopted: treat both keywords as positives**, matching the reference literature. This removes the ambiguity entirely and is the standard protocol.
- **Boundary shortcuts:** negatives come from the same device and pipeline as positives, so recording-protocol shortcuts are minimised. Clip-length differences must still be checked at prep time (positives are likely shorter than free-text negatives) — this is a required step-0 audit, not an assumption.
- **Hard negatives:** no purpose-built confusable set, but ~220 h of real on-device free-text speech is a far stronger and more honest source than mined confusables.

---

# Hey Snips

**Primary source:** [github.com/sonos/keyword-spotting-research-datasets](https://github.com/sonos/keyword-spotting-research-datasets) (the old `snipsco/` URL redirects here ✅); Coucke et al., [arXiv:1811.07684](https://arxiv.org/abs/1811.07684).

**Dataset 1 (Coucke et al. 2019)** 📄 from the repo README:

| Split | Positives | Speakers | Negatives |
|---|---:|---:|---:|
| train | 5,876 | 1,179 | 45,344 |
| dev | 2,504 | 516 | 20,321 |
| test | 2,588 | 520 | 20,821 |

**Dataset 2 (Leroy et al. 2019)** — 69,582 utterances, 1,374/200/200 speakers, built for *federated learning* with non-i.i.d. per-user partitions. Its structure serves a different research question than ours.

**Assessment.**

- Genuine purpose-built wake phrase, explicitly speaker-disjoint splits, and **"Hey Snips" (~2 syllables, ≈500–600 ms) fits our 605 ms RF better than anything else on the list.** The paper even uses end-of-keyword labeling — the same design our model implements.
- **Availability: REQUEST_REQUIRED.** ✅ The Google Form is live (HTTP 200) and access is granted afterwards by *temporary download URL*. Whether Sonos still processes requests promptly in 2026 — five years after the Snips product was discontinued — cannot be established without submitting and waiting. That is a scheduling risk on a time-limited project.
- **Licence: academic/research only, no commercial use, datasets must remain unmodified.** 📄 For a public GitHub portfolio this is exactly the "уже неудобная неопределённость" we were told to penalise: no WAV redistribution, and "unmodified" makes publishing derived features legally murky.
- **Far-field: weak.** Crowdsourced on contributors' own devices — near-field, uncontrolled. For a project whose stated goal is *device voice activation*, this loses the most important realism axis to Mobvoi.
- Negative hours per split are **not stated in the README** ⚠️ and I could not confirm them from the primary source.

**Verdict:** the strongest technical rival, and it wins on RF fit. It loses on availability risk, licence friction, 7× fewer positives, and absent far-field.

---

# MLPerf / Speech Commands Marvin

**MLPerf Tiny v1.3 Streaming Wakeword** ([mlcommons.org](https://mlcommons.org/2025/09/mlperf-tiny-v1-3-tech/)): a **synthesised 20-minute** stream containing **50 "Marvin" instances** with music/speech/traffic background; quality target ≤7 false negatives; "a detection is considered correct only if it occurs within one second of the end of the actual wakeword". 📄

This is a **hardware/latency/power benchmark, not a statistical detection benchmark**. 20 minutes of audio gives a FA/h resolution of 1/0.33 h = **3 FA/h** — an order of magnitude *worse* than the 3.5 h we already found inadequate. It fails R2 outright and cannot win.

It is still valuable as a *protocol reference*: its "within 1 s of the wakeword end" collar is a well-specified streaming detection criterion worth borrowing when we eventually build a streaming evaluation.

**Speech Commands v2 (Marvin)**: ~1,700–2,000 "marvin" clips, isolated 1-second recordings with the word roughly centred, plus ~6 minutes of `_background_noise_`. Fails R1 (positives), R2 (negative hours) and R5 (not a wake phrase), and the fixed 1 s clip with a centred word is a textbook **boundary shortcut** — precisely the defect R-list item we are trying to escape. Excellent licence (CC BY 4.0) and trivial size, but it is spoken-word classification, not voice activation.

---

# HI-MIA + HI-MIA-CW

**HI-MIA (SLR85)** ✅ [openslr.org/85](https://www.openslr.org/85/): Apache 2.0; train 36 GB / dev 5.1 GB / test 4.7 GB; 254/42/44 speakers; wake-up word "Hi, Mia"; 1 Hi-Fi mic + 16-channel circular arrays at 1/3/5 m in real homes.

**The decisive problem is task identity.** The page states plainly it is "**a far-field text-dependent speaker verification database** for AISHELL Speaker Verification Challenge 2019". Its negatives are *other speakers uttering the same wake word* (non-target trials), not non-keyword speech. For wake-word detection that means **there is essentially no non-keyword negative audio**, so R2 is unachievable — the exact failure mode we are escaping. Its far-field realism is the best of any candidate (10/10) and its licence is ideal, but it answers a different question.

**HI-MIA-CW (SLR120)** ✅ [openslr.org/120](https://www.openslr.org/120/): CC BY-SA 4.0; `data.tgz` **550,623,081 bytes** (HTTP 200 verified); **16,434 Mandarin confusion-word recordings**; 35 speakers, no overlap with HI-MIA; recorded at 48 kHz, released at 16 kHz. This is a purpose-built *confusable* supplement with **zero positives of its own** — a fine add-on to HI-MIA, never a primary corpus.

Combined, HI-MIA + HI-MIA-CW would give an excellent phonetic-confusability study and a poor low-FA study, at 46 GB. Wrong trade for us.

---

# Other Serious Candidates

- **MSWC (MLCommons Multilingual Spoken Words):** isolated single-word clips derived by forced alignment over Common Voice. No continuous audio, no device realism, not a wake phrase. Useful only as auxiliary negatives. Rejected.
- **Mycroft Precise / "Hey Mycroft":** Mycroft AI wound down around 2023. ⚠️ Availability uncertain and the community data was never at the scale required by R1/R2. Rejected on availability and size.
- **Wake Word Keyword Corpus — Alexa (Edge AI Foundation, released 22 Mar 2026):** the most interesting new entrant. The announcement wiki confirms the release date, the "Alexa" wake word and the Model Nova hosting URL, but **the dataset page itself is a JavaScript portal that returns no machine-readable specification**, so I could not establish positive counts, speaker counts, negative hours or licence from a primary source. ⚠️ Under the stated red-flag rule ("нельзя установить real positive count" and "фактически unavailable"), it **cannot win now**. It is the single best candidate to re-check in a few months — an *Alexa* corpus with real negatives would be an outstanding fit, and "Alexa" (3 syllables, ~600–700 ms) is a better RF match than the Mandarin phrases.

---

# Low-FA Statistical Audit

Requirement: measure around 1 FA/h, ideally with DET resolution well below it. `1/T` is the FA/h quantum; `3/T` is the approximate Poisson 95% upper bound when zero FAs are observed.

| Dataset | Dev neg hours | 1/T dev | Test neg hours | 1/T test | 3/T test | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **MobvoiHotwords** | **≈32–37** ⚠️ | **≈0.03** | **≈54–62** ⚠️ | **≈0.017** | **≈0.05** | **PASS, large margin** |
| Hey Snips DS1 | ⚠️ unstated | ⚠️ | ⚠️ unstated | ⚠️ | ⚠️ | Probably pass, unverifiable |
| MLPerf Tiny stream | — | — | 0.33 | **3.0** | 9.0 | **FAIL** |
| Speech Commands v2 | ~0.1 | ~10 | ~0.1 | ~10 | 30 | **FAIL** |
| HI-MIA | ~0 non-keyword | — | ~0 non-keyword | — | — | **FAIL** |
| *(old project, for scale)* | 3.50 | 0.286 | — | — | — | inadequate |

MobvoiHotwords improves our validation FA/h resolution by roughly **10×** and gives a sealed test set with ~0.017 FA/h granularity. At a 1 FA/h operating point on ~58 h of test negatives we would be permitting ~58 events — a statistically stable operating point rather than the 3-event knife-edge we had.

---

# Leakage / Shortcut Audit

| Risk | MobvoiHotwords finding |
|---|---|
| Speaker leakage | ✅ **Zero** overlap train/dev/test among 788 positive speakers; positives ∩ negatives = 0 |
| Utterance duplication | ✅ **Zero** utterance-ID collisions across all six split files |
| Session/device leakage | ⚠️ No session or device IDs. Single device model, so device leakage is moot; session leakage is unverifiable — must be declared as a residual limitation |
| Negative speaker leakage | ⚠️ ~84% of negatives have no speaker ID, so speaker disjointness **cannot be verified for negatives**. Declare it |
| Embedded-keyword contradiction (R4) | Low risk; fully removed by treating **both** keywords as positives |
| Boundary/length shortcut | ⚠️ **Not yet checkable** — durations aren't in the metadata. Positives are likely shorter than free-text negatives. Required step-0 audit: duration distributions by class, and report whether a length-only classifier is informative |
| Evaluation reuse | ✅ Fresh corpus. Dev is untouched; test can be sealed from day one |
| FA/h honesty (R9) | The official Kaldi metric is `FP / (duration/3600)` with **at most one FP per utterance** over a set of segmented utterances. This is a **per-utterance surrogate, not always-on streaming FA/h** — and it is what every published number on this corpus uses. We inherit both the limitation and the comparability |

---

# Same-Model Compatibility

`SAME_MODEL_COMPATIBILITY = 8/10` for MobvoiHotwords.

| Requirement | Status |
|---|---|
| 16 kHz | ✅ compatible |
| Mono | ✅ single-channel smart-speaker capture (unlike HI-MIA's 16-ch arrays) |
| Causal processing, temporal outputs | ✅ unchanged |
| TOP-K (k=3) weak supervision | ✅ clip-level `keyword_id` is exactly the label TOP-K consumes; **no other supervision is required or implied** |
| Event inference (smoothing + refractory) | ✅ unchanged |
| Frontend (25 ms / 10 ms / 40 log-Mel / `center=False`) | ✅ unchanged; normalization statistics recomputed from the new TRAIN only |
| **Target duration vs 605 ms RF** | ⚠️ **the one weak point** |

**Can we run a first benchmark changing ONLY the dataset? Yes.** Architecture, frontend, TOP-K objective, optimiser, postprocessing and seeds all carry over unmodified. The label format matches. This is the cleanest same-model swap available among all candidates except Hey Snips.

## TOP-K label compatibility

MobvoiHotwords provides **clip-level labels only** — no timestamps, no frame labels, no alignments. That is precisely what TOP-K needs, and it removes the temptation to change the objective. There is no better supervision available to be tempted by. **Keep TOP-K.**

## The one real red flag: 605 ms receptive field

`嗨小问` is 3 syllables; `你好问问` is 4. At typical device-directed Mandarin rates these plausibly run **≈650–800 ms and ≈800–1,000 ms** ⚠️ (estimate — *not* measured, and the corpus provides no phrase-duration annotation). Our RF is 605 ms, so **no single output frame is likely to see the entire phrase**, especially for the 4-syllable one.

Under the stated rules this triggers the red flag "target acoustically incompatible with current model RF". I take the exception deliberately, for four reasons:

1. **It degrades, it does not invalidate.** A causal end-anchored detector sees the final 605 ms — for `嗨小问` that is nearly the whole phrase, for `你好问问` roughly the last three of four syllables (`好问问`), which remains highly discriminative.
2. **End-anchored detection is the standard design, not a workaround.** Coucke et al. explicitly use "custom target labeling that requires detecting only the keyword's end" for exactly this class of model.
3. **Our own model already behaves this way.** The causal occlusion diagnostic showed it uses ~390–450 ms of its 605 ms field, with the newest 100 ms contributing nothing — it is already an end-anchored detector operating on a sub-phrase.
4. **TOP-K aggregates several frames.** The union of the pooled frames' receptive fields spans more than 605 ms of history.

The correct response is to **measure it, pre-register it and report it** — not to hide it and not to change the architecture mid-comparison. If Phase 2 shows high FRR, phrase-vs-RF mismatch becomes the leading pre-registered hypothesis and an RF ablation becomes the natural Phase 3. That is a strong interview narrative, not a weakness.

---

# Licensing and Availability

| Dataset | Licence | Commercial | Redistribute WAVs | Publish weights | Publish derived metrics | Portfolio risk |
|---|---|---|---|---|---|---|
| **MobvoiHotwords** | **Apache 2.0** | ✅ yes | ✅ yes (attribution) | ✅ yes | ✅ yes | **none** |
| Hey Snips | Research/academic only | ❌ no | ❌ no | ⚠️ unclear | ⚠️ "unmodified" clause | **moderate** |
| HI-MIA / SLR85 | Apache 2.0 | ✅ | ✅ | ✅ | ✅ | none |
| HI-MIA-CW / SLR120 | CC BY-SA 4.0 | ✅ | ✅ (share-alike) | ✅ | ✅ | low |
| Speech Commands v2 | CC BY 4.0 | ✅ | ✅ | ✅ | ✅ | none |

For MobvoiHotwords we ship a **downloader script plus the derived split manifests**, never the audio — standard practice and fully permitted anyway under Apache 2.0. Citation: OpenSLR SLR87 and Hou et al. (2019).

## Storage and compute practicality — stated honestly

- Download **16.6 GiB** (one archive; it cannot be partially fetched) + 6 MB metadata. Decompressed ≈ 25–30 GB ⚠️.
- Precomputed 40-band log-Mel features for all 292k utterances at float16 ≈ **8–9 GB** ⚠️ — comfortable on a 16 GB Mac if features are memory-mapped rather than loaded whole.
- **Training time is the real cost.** With all 43,625 positives presented once per epoch at 32 positives/batch, that is ~1,364 batches/epoch versus 9 today — roughly **150× more compute per epoch**. Extrapolating from the current ~0.41 s/batch on CPU: **≈9 min/epoch, ≈4.5 h per seed for 30 epochs, ≈14 h for three seeds.** Feasible overnight on the Mac, comfortable on Colab GPU, but it is no longer a 4-minute experiment. Storage score 6/10 reflects this.

---

# Head-to-Head

| Axis | MobvoiHotwords | Hey Snips DS1 | MLPerf Marvin | HI-MIA(+CW) |
|---|---|---|---|---|
| Real wake phrase | ✅ ×2, commercial device | ✅ | ✅ but from isolated clips | ✅ |
| TRAIN positives | **43,625** | 5,876 | ~2,000 | many (wrong task) |
| Negative hours (test) | **≈54–62 h** | ⚠️ unstated | **0.33 h** | ≈0 non-keyword |
| Low-FA measurable at 1 FA/h | ✅ strongly | probably | ❌ | ❌ |
| Speaker-disjoint | ✅ **verified myself** | ✅ stated | partial | ✅ |
| Far-field realism | ✅ 1/3/5 m balanced | ❌ near-field | ❌ | ✅ best |
| Availability Aug 2026 | ✅ **direct, no form** | ⚠️ form + temp URL | ✅ | ✅ |
| Licence for public repo | ✅ **Apache 2.0** | ⚠️ non-commercial | ✅ | ✅ |
| 605 ms RF fit | ⚠️ **marginal** | ✅ **best** | ✅ | ⚠️ |
| Continuous stream | ❌ segmented | ❌ segmented | ✅ synthetic | ❌ |

**Why MobvoiHotwords wins for *our* project specifically.** Our failure list is dominated by three things: too few positives, too few negative hours, and unverifiable speaker splits. MobvoiHotwords fixes all three by wide margins — 163× more TRAIN positives, ~10–18× more negative hours, and speaker-disjointness I verified myself rather than took on faith. It adds the one thing our stated goal ("on-device voice activation") most needed and Golos never had: controlled far-field structure at 1/3/5 m with TV/music noise. And it is downloadable today under Apache 2.0 with no gatekeeper.

Hey Snips beats it on exactly one axis that matters to us — RF fit — and one that matters generally, near-field cleanliness. But it is 7× smaller in positives, has no far-field, sits behind a request form of unknown latency, and carries a non-commercial licence into a public portfolio. Trading a *measurable, reportable* RF limitation for *unquantifiable* availability and licence risk is the wrong trade on a deadline.

MLPerf Marvin and HI-MIA each fail a hard requirement outright (negative hours; task identity).

---

# Final Winner

## `GO_WITH_MOBVOIHOTWORDS`

**#1 BEST — MobvoiHotwords (SLR87)**
**#2 SECOND BEST — Hey Snips Dataset 1** (take it if the RF question dominates and the request is granted quickly)
**#3 THIRD BEST — HI-MIA + HI-MIA-CW** (only for a phonetic-confusability study, not for low-FA)

- **BEST IF WE REQUIRE SAME MODEL:** MobvoiHotwords — clip labels match TOP-K exactly; only the RF caveat, which is measurable. (Hey Snips is the better *pure* RF fit; it loses on availability.)
- **BEST FOR REAL WAKE-WORD SCIENCE:** MobvoiHotwords — the only candidate with both purpose-built device positives at scale and ~220 h of matched-device negatives.
- **BEST FOR FAST PORTFOLIO IMPLEMENTATION:** MobvoiHotwords — no access form, Apache 2.0, canonical Kaldi prep, and published baselines at FRR @ 0.5 FA/h for direct comparison.

**No hybrid.** A secondary negative source is unnecessary: ≈54–62 h of sealed same-device test negatives already exceeds the ≥20 h bar threefold. Adding an external long-form corpus would inject uncontrolled domain mismatch and make FA/h *less* interpretable, not more.

## Pre-GO checklist

| Check | Result |
|---|---|
| Positives in the thousands, not "big corpus" | ✅ 43,625 TRAIN, counted from metadata |
| Enough distinct speakers | ✅ 788 (474 train) |
| Speaker-disjoint evaluation | ✅ verified: 0 overlap |
| Enough negative hours | ✅ ≈32–37 h dev, ≈54–62 h test ⚠️ derived |
| Low-FA statistically measurable | ✅ ≈0.017 FA/h test resolution |
| Target is a real wake phrase | ✅ two commercial device wake words |
| No obvious boundary shortcut | ⚠️ **must audit clip durations at step 0** |
| No `телеканал`-style contradiction | ✅ removed by using both keywords as positives |
| Same-domain negatives | ✅ same smart speaker |
| Far-field / noise realism | ✅ 1/3/5 m, 6 angles, TV/music, 0/15/30 dB |
| Download works in 2026 | ✅ HTTP 200, 17.87 GB |
| Licence suitable | ✅ Apache 2.0 |
| 605 ms RF does not invalidate the task | ⚠️ **FAIL-with-exception** — justified above; must be measured and pre-registered |
| Test can stay sealed | ✅ `p_test`/`n_test` never opened |
| FA/h not passed off as streaming | ⚠️ **must be stated**: per-utterance surrogate, matching the corpus's own official metric |

Three items are ⚠️ rather than ✅. None is a blocker; all three are **declarations to write into the protocol**, which is exactly the discipline this project already practises.

---

# Proposed Controlled Experiment

**Phase 2 — `mobvoi-controlled-v1`: change the dataset, nothing else.**

**Frozen and unchanged:** frontend (16 kHz, 25 ms / 10 ms, 40 log-Mel, Slaney, 20–8000 Hz, `center=False`); the 40,561-parameter causal Conv1D with RF 59 frames = 605 ms; TOP-K `k=3`; BCE on the pooled logit; AdamW lr 1e-3, wd 1e-4, clip 1.0; postprocessing (5-frame causal smoothing, 50-frame refractory); checkpoint selection by validation max-frame ROC AUC; **seeds 17 / 29 / 43**; weights trained from scratch. Normalization statistics recomputed from the new TRAIN only.

**Step 0 — audit before any gradient (no training):**
1. Compute exact durations for all six splits; record true negative hours and the resulting `1/T`.
2. **Duration distribution by class** — confirm a length-only classifier is uninformative, or declare the shortcut.
3. **Measure the wake-phrase duration** on a sample of positives (energy-based endpointing is enough) and report the fraction whose phrase exceeds 605 ms. This is the pre-registered RF-mismatch measurement.
4. Re-verify speaker disjointness on the downloaded metadata and record the hashes.

**Data policy:** both keywords are positives. Official `p_train`/`n_train` for training, `p_dev`/`n_dev` for checkpoint and threshold selection. **`p_test`/`n_test` sealed, opened once, at the end, never for tuning.**

**Fix before running:** carry over the run-health guard the HARD post-mortem exposed — a run whose `train_loss` never drops below 0.65 is `DEGENERATE` and is reported as such rather than silently averaged. Disable patience-based early stopping in favour of the full epoch budget, since the plateau-escape failure was caused by patience counting from epoch 1.

**Primary metric:** mean event FRR at **0.5 FA/h** on DEV — the operating point used by the published literature on this corpus, so our compact CNN becomes directly comparable to reported baselines.

**Secondary diagnostics (do not change the verdict):** DET across 0.1 / 0.5 / 1 / 2 / 5 FA/h; per-seed max-frame ROC AUC; **FRR conditioned on distance (1/3/5 m) and on `noise_volume` (0/15/30 dB)** — the strongest portfolio output this dataset enables; per-keyword FRR; per-seed plateau-escape flag.

**Acceptance:** mean DEV FRR ≤ 25% at 0.5 FA/h with all three seeds converged → the pipeline is validated and the sealed test may be opened once.
**Regression:** mean DEV FRR ≥ 60% with all three seeds converged → the pre-registered leading hypothesis is phrase-duration vs 605 ms RF, and Phase 3 is a single RF ablation.
**Stopping rule:** one run of three seeds. No architecture tuning, no loss change, no hyperparameter search, no extra seeds after seeing results.

---

# Reasons Not To Choose The Others

- **Hey Snips DS1** — gated behind a request form with unknown 2026 response latency; non-commercial, no-modification licence in a public portfolio; 5,876 TRAIN positives (7× fewer); near-field crowdsourced audio with no far-field structure; negative hours unstated in the primary source. Its RF advantage is real but does not offset four risks, two of which are outside our control.
- **Hey Snips DS2** — designed for federated/non-i.i.d. research; its per-user partitioning answers a different question and complicates a clean speaker-disjoint low-FA protocol.
- **MLPerf Tiny Streaming Wakeword** — 20 minutes of stream gives 3 FA/h resolution, worse than the 3.5 h we already rejected. It is a power/latency benchmark. Borrow its "within 1 s of wakeword end" collar; do not train on it.
- **Speech Commands v2 (Marvin)** — isolated 1 s clips with the word centred: a textbook boundary shortcut, ~2,000 positives, minutes of background audio. Word classification, not voice activation.
- **HI-MIA (SLR85)** — a text-dependent *speaker verification* corpus. Its negatives are other speakers saying the same wake word, so non-keyword negative audio is essentially absent and low-FA evaluation is impossible. Best far-field realism of any candidate, wrong task, 46 GB.
- **HI-MIA-CW (SLR120)** — zero positives; a confusable supplement only.
- **MSWC** — isolated single-word clips from forced alignment; no continuous audio, no device realism, no wake phrase.
- **Mycroft Precise** — organisation defunct since ~2023; availability uncertain and scale far below R1/R2.
- **Wake Word Keyword Corpus — Alexa (Edge AI Foundation, Mar 2026)** — the most promising future option, but its specification sits behind a JavaScript portal and I could not establish positive counts, negative hours or licence from any primary source. Unscorable today; **re-check in ~3 months**, because an Alexa corpus with real negatives and a ~600–700 ms phrase would fit our RF better than Mandarin.

---

## Sources

- [OpenSLR SLR87 — MobvoiHotwords](https://www.openslr.org/87/)
- [OpenSLR SLR85 — HI-MIA](https://www.openslr.org/85/)
- [OpenSLR SLR120 — HI-MIA-CW](https://www.openslr.org/120/)
- [Kaldi recipe `egs/mobvoihotwords/v1`](https://github.com/kaldi-asr/kaldi/tree/master/egs/mobvoihotwords/v1) — `local/prepare_data.py`, `local/mobvoi_data_download.sh`, `scripts/wakeword/compute_metrics.py`
- [Wang et al., Wake Word Detection with Streaming Transformers (arXiv:2102.04488)](https://arxiv.org/abs/2102.04488)
- [Sonos keyword-spotting-research-datasets](https://github.com/sonos/keyword-spotting-research-datasets)
- [Coucke et al., Efficient keyword spotting using dilated convolutions and gating (arXiv:1811.07684)](https://arxiv.org/abs/1811.07684)
- [MLPerf Tiny v1.3 streaming benchmark](https://mlcommons.org/2025/09/mlperf-tiny-v1-3-tech/)
- [MLCommons tiny benchmark repo](https://github.com/mlcommons/tiny)
- [Edge AI Foundation — Wake Word Keyword Corpus, Alexa](https://wiki.edgeaifoundation.org/wiki/new-dataset-available-wake-word-keyword-corpus-alexa/)
