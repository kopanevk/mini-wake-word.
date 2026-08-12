# `канал` controlled KWS — frozen split design

## Status

Target is frozen as the lemma-family **`канал`**. This preparation step is metadata-only: no gradients, feature extraction, or TEST/FA/confusable evaluation occurred.

Included forms: `канал, канала, каналу, каналом, канале, каналы, каналов, каналам, каналами, каналах`.

## Frozen assignments

| pool | utterances | positives | negatives | hours |
| --- | ---: | ---: | ---: | ---: |
| TRAIN positive | 267 | 267 | 0 | 0.269616 |
| VALIDATION positive | 57 | 57 | 0 | 0.059346 |
| sealed TEST positive | 58 | 58 | 0 | 0.056344 |
| TRAIN negative | 4,638 | 0 | 4,638 | 5.000004 |
| VALIDATION negative | 3,225 | 0 | 3,225 | 3.499902 |
| sealed FINAL FA holdout | 4,142 | 0 | 4,142 | 3.794010 |
| sealed PHONETIC_CONFUSABLE | 31 | 0 | 31 | 0.035665 |

All 382 unique positive utterances are assigned once. Their 401 target occurrences are split before any slicing or augmentation. The 362 upstream TRAIN/VALIDATION positives were assigned by the custom deterministic grouped split; as a conservative scope guard, all 20 upstream TEST positives were placed in the sealed custom TEST and none entered development. The sealed custom TEST also contains 38 grouped positives from upstream TRAIN/VALIDATION, so it is not merely the official Golos test partition. Likewise, all upstream TEST negatives were sealed before model development.

Positive grouping keeps exact normalized transcripts together. For target-free transcripts, a stricter near-duplicate relation is used before negative-pool assignment: assistant/number canonicalization followed by at most one whole-token insertion, deletion, or substitution for transcripts of at least four tokens.

## Validation FA/hour resolution

VALIDATION negatives provide **3.499902 h**. One observed event changes the empirical rate by **0.285722 FA/h**. The approximate zero-event upper bound is `3/T = 0.857167 FA/h`; the exact two-sided Garwood 95% upper bound is **1.053995 FA/h**.

The primary operating point was frozen before training at **1.0 FA/h**. Threshold selection uses the lowest validation threshold with observed events no greater than `floor(budget × T)`. It does not require zero observed false activations. Nearby operating points are also reported, but only the 1.0 FA/h point is primary.

## Integrity guarantees

- Cross-pool utterance-ID overlap: **0**.
- Cross-pool exact normalized-transcript overlap: **0**.
- Cross-pool predeclared near-duplicate component overlap within each label: **0**.
- Malformed metadata lines: **0**; duplicate source IDs: **0**.
- One null-transcript 0.1 s source row is quarantined and is not declared negative evidence.
- Positive-form absence was asserted for every negative pool.
- Split happens at original `utterance_id`/source-row level. Every later view inherits that assignment.

Speaker/session/original-recording IDs are absent from the available metadata. Therefore utterance and transcript disjointness are verifiable, but speaker/session/recording disjointness is not.

## Sampler and sealed evaluation data

The sampler is frozen at 32 positives + 32 negatives per batch, with `ceil(N_train_positive/32)` batches per epoch. Every TRAIN positive appears once per epoch before only the minimal fill repetitions; negative examples are drawn without replacement within the epoch until needed. The exact per-seed presentation statistics are recorded during training and must be identical between CLEAN and AUGMENTED arms.

Only `development_train.jsonl` and `development_validation.jsonl` may be opened by the training script. Custom TEST, FINAL_FA_HOLDOUT, and PHONETIC_CONFUSABLE manifests are sealed after this preparation and are excluded from the protocol's model-development read set.

## Frozen hashes

The full hashes are stored in `protocol.json`. Key manifests:

| manifest | SHA-256 |
| --- | --- |
| `final_fa_holdout_ids.txt` | `9da8b6450a636106dac6ff237bd578556618598b3752fadab6076d0be617f4be` |
| `phonetic_confusable_ids.txt` | `e97c5751611af341c59b48615268b757683d0e6b8dff62b2ed5f332bccf5d244` |
| `test_positive_ids.txt` | `b8bd5be417714fc0108ee0245e24eef290ef273e113e1e401b99956900d8e0c9` |
| `train_negative_ids.txt` | `6d3ebdd55686bfd6b6f3b5b838c02040397ee298a781d273a9d6a90ffb901e39` |
| `train_positive_ids.txt` | `743fb424fedd8a71eecc9ee2a084ccf9f259ee6054f38ac03ce996e53452a34a` |
| `validation_negative_ids.txt` | `ae14dbb43b056da232ec58fd83b05711be602c0b8e43f5c77e93982856de5151` |
| `validation_positive_ids.txt` | `9191bbbb45eedb50e425808c2f429f7746564d364d4b1020d2c01dc68b361018` |
| `development_train.jsonl` | `4a071f4392d308bf5cef1bc73c0000b7ed531fd5b9ff81c6759d811b0cb66b95` |
| `development_validation.jsonl` | `c611b8cc3ae5edf7b8cfb71fd7b049daf10b3e1ffa246c423d7be8e59db0f0a1` |

## Limitations

- Only **382 real positive utterances** exist; stochastic augmentation does not create new independent observations.
- Speaker/session metadata are absent.
- Golos farfield consists of cut utterances, not an always-on stream.
- Only the existing compact Standard Causal Conv1D is tested.
- Production low-FA/hour claims require substantially more independent negative audio.

TEST, FINAL_FA_HOLDOUT, and PHONETIC_CONFUSABLE remain unopened for model development.
