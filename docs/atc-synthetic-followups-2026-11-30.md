# Synthetic follow-ups and English diagnostic — 2026-11-30

**The completed follow-ups did not improve the incumbent.** Stronger radio effects and new Qwen voices were tested; none met the predefined replication rule. The [confirmed 75-minute result](atc-final-confirmation-2026-11-30.md) remains unchanged: our incumbent scored 13.8690% WER versus RASR’s 15.1686%.

## Completed development comparisons

These results use the separate fixed development set: 100 clips, 1,104 words and 75 source recordings. Lower is better. Each arm selected its lowest beam-4 error count from steps 1,000/2,000/3,000/4,000, breaking ties by the earlier checkpoint. All arms started independently from the incumbent.

| Experiment | Arm | Selected step | Errors / 1,104 | Development WER | English WER |
| --- | --- | ---: | ---: | ---: | ---: |
| Incumbent | — | — | **141** | **12.7717%** | **4.7259%** |
| Matched 326-text subset | control | 4,000 | 145 | 13.1341% | 4.9905% |
| Matched 326-text subset | voice | 1,000 | 146 | 13.2246% | 4.7259% |
| Matched 326-text subset | radio | 1,000 | 144 | 13.0435% | 4.8015% |
| Full 2,962-text pool | control | 1,000 | 145 | 13.1341% | 4.9905% |
| Full 2,962-text pool | radio | 1,000 | 143 | 12.9529% | 4.9149% |

RASR remains better on this development set at 110/1,104 errors (9.9638%). That does not change the opposite ranking on the separate 75-minute benchmark. The two evaluation sets must not be conflated.

### Matched voice/radio experiment

We generated 600 additional Qwen utterances using six fictional voice profiles, including accent-targeted profiles. Automated dual-recognizer and pair checks retained 326 shared texts, yielding 652 clean/noisy rows per arm. Control used original Magpie audio, voice used Qwen audio, and radio used original clean audio with stronger radio effects. Every arm had the same text set and source weights. Automated admission does not establish accent authenticity or replace human review. These additional Qwen utterances are outside the winning model’s training lineage and do not change its published synthetic totals.

This experiment retained only 11.01% of the incumbent’s 2,962 synthetic texts and four of six families. The matched comparison is valid within that subset, but the result does not establish that voice diversity generally cannot help. Narrowing the pool is a possible limitation, not a demonstrated cause of regression.

### Full-pool radio experiment

The follow-up retained all 2,962 admitted texts, all six families and 5,924 clean/noisy rows per arm. It reused original labels and clean audio; only the noisy variant differed between control and radio. No new TTS was generated. All 326 earlier radio waveforms were reproduced exactly. An independent audit checked 8,886 distinct source/transformed waveforms, and preparation rechecked configured source hashes.

Both completed studies used 63% filtered real / 27% Gold TRAIN / 10% synthetic, no English replay, seed 42, fresh AdamW, peak LR 1e-5 and 4,000 updates on eight A100 GPUs in FP32 with global batch 16. Decoder, normalization and runtime were unchanged. Smoke/resume weights were discarded.

Full-pool radio produced two fewer development errors than control, but two more than the incumbent. The descriptive recording-bootstrap 95% interval for radio minus incumbent is **−0.5758 to +1.0135 percentage points**; versus control it is **−0.9251 to +0.3802 points**. Neither comparison establishes a gain. Both full-pool arms selected step 1,000, their earliest evaluated checkpoint.

## English check of the incumbent

On the fixed 128-clip LibriSpeech test-clean subset (2,645 words, 16.1455 minutes), the incumbent and RASR used matching inference and normalization. Beam 4 was fixed before the check; greedy was diagnostic.

| Model | Beam-4 errors / 2,645 | Beam-4 WER | Greedy errors / 2,645 | Greedy WER |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 125 | **4.7259%** | 132 | 4.9905% |
| RASR | 360 | 13.6106% | 383 | 14.4802% |

This is a small clean read-speech diagnostic, not a comprehensive English benchmark. English was informational and did not reselect the ATC winner. The final ATC stage had no English replay; earlier stages did.

## Ongoing next test

A separate gentler-adaptation experiment has been submitted using the exact audited full-pool audio: peak LR 2e-6, minimum LR 2e-7, warmup 40, 2,000 updates, and evaluations at 250/500/1,000/2,000 steps. This tests a combined learning-rate/budget/checkpoint change, not an isolated causal effect. There was no WER result for this experiment at publication.

Radio must strictly beat both the incumbent and the matched control before seed-43 replication. Replication fixes the discovery-selected endpoints in advance. Only a verified replicated candidate may proceed to a separately frozen comparison with the incumbent on the unchanged 75-minute benchmark. The additional approximately 25 minutes remains excluded.

## Evidence and limitations

The [aggregate evidence snapshot](../reports/atc-synthetic-followups-2026-11-30.json) records every development checkpoint score, model and prediction hashes, verification-receipt hashes, bootstrap comparisons and English scores. Completed study artifacts were independently aligned and rescored, and actual exported model hashes were verified.

These are repeated exploratory comparisons on previously inspected development data. Selecting the best checkpoint and inspecting multiple experiments limits interpretation of small differences and their intervals. No follow-up model was promoted, and neither completed study reran the 75-minute benchmark. The existing benchmark result also retains its documented overlap/ancestry limitations.

ATCO2 Project Data, ELRA catalogue (http://catalog.elra.info), ISLRN: 589-403-577-685-7, ELRA ID: ELRA-S0484.

This report distributes aggregate results only; it does not distribute dataset or model artifacts or grant rights to them.
