# Where Parakeet’s ATC training and evaluation recordings come from

18 December 2026 · P4-derived Parakeet · ATCO2

**Europe accounts for 99.84% of Silver training audio and 58.09% of Gold evaluation audio.** Australia accounts for the remaining 0.16% of Silver and 41.91% of evaluation time. Sydney alone contributes 631 of 1,269 evaluation clips (49.72%).

**US coverage remains unmeasured.** The Silver pool, one-hour annotation batch and fixed Gold benchmark contain no US recordings. We did not run a separate US benchmark for these Parakeet results. Geography identifies the recording airport. A pilot speaking on that frequency may come from anywhere.

## Training, annotation and evaluation

| Recording location | Silver hours | Silver time | Annotation clips | Gold eval clips | Gold eval minutes | Gold eval time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Czechia | 206.49 | 65.61% | 234 | 40 | 2.94 | 3.88% |
| Switzerland | 107.46 | 34.15% | 216 | 574 | 38.78 | 51.19% |
| Estonia | 0.17 | 0.05% | 12 | 0 | 0.00 | 0.00% |
| Slovakia | 0.08 | 0.02% | 11 | 24 | 2.29 | 3.02% |
| Australia | 0.52 | 0.16% | 29 | 631 | 31.75 | 41.91% |
| United States | 0.00 | 0.00% | 0 | 0 | 0.00 | 0.00% |
| **Total** | 314.72 | 100.00% | 502 | 1,269 | 75.76 | 100.00% |

The two time columns expressed as percentages allow a direct comparison. Clip lengths vary. Totals use unrounded values.

- **Silver** covers 396,450 machine-transcribed clips available for the earlier ATCO2 adaptation. These hours describe the source pool. Repeated sampling, general English replay, human-reviewed Gold and synthetic speech are separate.
- **Annotation** covers a one-hour selection from Silver. Of 502 clips, 473 (94.22%) are European and 29 are Australian. The selection targeted specific words and broader coverage. It adds no new recording hours to the Silver inventory.
- **Gold evaluation** covers 768 source recordings and 13,851 reference words. Europe contributes 638 clips (50.28%) and Australia 631 (49.72%). All Australian evaluation audio comes from Sydney.

## Does geography explain the word error rate?

On individual clips, Parakeet’s word error rate (WER) was about 0.62 percentage points higher in Sydney than in Europe. With offline context, Sydney scored about 0.32 points lower. The ordering changes with decoding, so these results provide little basis for blaming geography alone. Airport, radio quality, message type and the availability of related transmissions may all affect the comparison.

Each result shows word errors and WER. We sum substitutions, deletions and insertions within each region and divide by its reference word count.

| Region | Reference words | Parakeet per clip | Parakeet offline | RASR beam 16 |
| --- | ---: | ---: | ---: | ---: |
| Europe | 7,896 | 1,167 (14.78%) | 1,151 (14.58%) | 1,152 (14.59%) |
| Australia | 5,955 | 917 (15.40%) | 849 (14.26%) | 928 (15.58%) |
| **Overall** | 13,851 | 2,084 (15.05%) | 2,000 (14.44%) | 2,080 (15.02%) |

The offline pass chooses among the same Parakeet transcript candidates using repeated words and phrases from other transmissions in the recording, including later ones. This removed 84 errors overall, 68 in Sydney and 16 in Europe. RASR received no equivalent context. Use the per-clip column for comparisons that require each transmission to stand alone.

This is a repeatedly used regression benchmark. An earlier P3 validation split included 528 of these clips. The results describe performance on this set and cannot establish generalization to new airports or US operations.

## What went into the model

The P4 lineage started with Parakeet TDT 0.6B v3, adapted with the Silver pool and roughly 315 hours of LibriSpeech general English replay, followed by Gold refinement. The geographic breakdown above applies only to the real ATCO2 Silver pool. We cannot assign a single airport distribution to all model training.

| Training source | December 10 flat blend (15.07% WER) | December 16 lexicon refinement |
| --- | ---: | ---: |
| Human-approved Gold (639 clips) | 45% | 45% |
| Targeted synthetic speech | 20% | 20% |
| Simulator-style synthetic speech | 31.5% | 19.5% |
| Radio-style synthetic speech | 3.5% | 3.5% |
| New synthetic vocabulary examples | 0% | 12% |
| **Total expected training draws** | **100%** | **100%** |

The 100-step refinement froze the acoustic encoder. The team used aggregate ATCOSIM phrase frequencies and training vocabulary to write original prompts, rendered them with four Qwen voices, and checked clean and radio variants with Whisper and Canary. The new pool contained 687 accepted clips (45 minutes 25 seconds), of which 194 distinct clips appeared in training. The generator used no original ATCOSIM audio. The final change from 15.05% to 14.44% came entirely from offline transcript selection.

## Recommended next step for US coverage

Reserve a human-transcribed US test set across several airports and frequencies before adapting the model. Keep its source recordings separate from training and report per-clip and offline WER separately. Use that baseline to decide how much additional US training audio to source.

## Airport detail and verification

| Airport code | Silver hours | Silver time | Annotation clips | Gold eval clips | Gold eval minutes | Gold eval time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Czechia · LKPR | 191.75 | 60.93% | 169 | 28 | 2.16 | 2.84% |
| Czechia · LKTB | 14.75 | 4.69% | 65 | 12 | 0.79 | 1.04% |
| Switzerland · LSZB | 88.71 | 28.19% | 116 | 95 | 6.85 | 9.04% |
| Switzerland · LSZH | 16.74 | 5.32% | 74 | 206 | 16.06 | 21.20% |
| Switzerland · LSGS | 2.01 | 0.64% | 26 | 273 | 15.88 | 20.95% |
| Estonia · EETN | 0.17 | 0.05% | 12 | 0 | 0.00 | 0.00% |
| Slovakia · LZIB | 0.08 | 0.02% | 11 | 24 | 2.29 | 3.02% |
| Australia · YSSY | 0.18 | 0.06% | 11 | 631 | 31.75 | 41.91% |
| Australia · YBBN | 0.34 | 0.11% | 18 | 0 | 0.00 | 0.00% |

| Evaluation airport | Reference words | Parakeet per clip | Parakeet offline | RASR beam 16 |
| --- | ---: | ---: | ---: | ---: |
| LKPR | 366 | 58 (15.85%) | 58 (15.85%) | 54 (14.75%) |
| LKTB | 134 | 19 (14.18%) | 18 (13.43%) | 9 (6.72%) |
| LSGS | 3,021 | 482 (15.95%) | 472 (15.62%) | 512 (16.95%) |
| LSZB | 1,187 | 103 (8.68%) | 103 (8.68%) | 119 (10.03%) |
| LSZH | 2,814 | 462 (16.42%) | 462 (16.42%) | 420 (14.93%) |
| LZIB | 374 | 43 (11.50%) | 38 (10.16%) | 38 (10.16%) |
| YSSY | 5,955 | 917 (15.40%) | 849 (14.26%) | 928 (15.58%) |

The December 17 Silver airport inventory, December 11 annotation packet summary, fixed Gold test metadata and December 16 readback error audit supply the aggregates above. No audio, transcripts or recording identifiers are included.

See the [training history and synthetic data design](parakeet-atc-finetuning-report-2026-12-10.md), [checkpoint lineage](model-training-data.md) and [evaluation exposure audit](evaluation-tracker.md).
