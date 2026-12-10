# Nemotron Transcribe ATC fine-tuning

*Experiment history and results through December 10, 2026*

We fine-tuned the offline **Nemotron 3.5 Transcribe 30B-A4B** model for air traffic control (ATC) speech. Word error rate (WER) fell from **44.90% to 17.50%** on the fixed 75-minute ATCO2 Gold core, a reduction of **3,795 word errors**, or **61.0%** relative. The selected checkpoint also scored **1.97%** on the custom English regression guard, compared with **1.70%** for the base. This study concerns the offline Transcribe model. The N4 streaming model has a separate training and evaluation record. [December benchmark briefing](atc-rasr-transcribe-briefing-2026-12-10.md#nemotron-transcribe-experiments) · [N4 and P4 checkpoint comparison](checkpoint-comparison-n4-p4.md)

## Evaluation

| Set | Coverage | Role |
| --- | --- | --- |
| Reviewed ATCO2 development | 100 clips, 1,104 reference words | Rank candidate checkpoints by pooled word errors |
| English guard | 128 LibriSpeech `test-clean` clips, 2,645 words | Limit regression to 2 absolute WER points above the original base |
| Fixed ATCO2 Gold core | 1,269 clips from 768 recordings, 13,851 words, 75.76 minutes | Compare selected checkpoints after the selection lock |

We decoded saved checkpoints using native NeMo with fixed English transcription prompts, sampling and thinking disabled, and a duration-based output cap between 128 and 512 tokens. References and hypotheses used the same lexical normalization. WER pools substitutions, deletions and insertions over all reference words. December candidates had to improve on their development parent, satisfy the English guard and produce zero capped development outputs. Core WER includes all outputs, including capped repetitions. The English guard is a custom subset used during selection. [Pilot scoring contract](nemotron-transcribe-atc-pilot-2026-11-06.md#execution-and-decision-rules) · [December evaluation and benchmark exposure](atc-rasr-transcribe-briefing-2026-12-10.md#results-on-the-fixed-atco2-core)

The Gold core is a repeatedly used regression benchmark. The study's P3/P4 audit traces 528 core clips to earlier validation and finds no recording match for the remaining 741 in the audited manifests. Upstream pretraining and teacher exposure remain unresolved. December Transcribe runs with 1,032 Gold training clips used the separate 234-clip extension for training. Their held-out ATC measurements cover reviewed development and the 1,269-clip core. [Source-overlap audit](atco2-training-overlap-audit-2026-11-06.md) · [Historical validation exposure](atc-morning-brief-2026-12-08.md) · [December Gold scope](atc-rasr-transcribe-briefing-2026-12-10.md#nemotron-transcribe-experiments)

## November pilot and Silver parent

**The 500-update pilot regressed.** The pilot used 20 hours of machine-labelled ATCO2 Silver and 5 hours of LibriSpeech replay. It trained rank-32, alpha-64 LoRA and the modality projection with the speech encoder frozen. The initial distributed smoke test failed when strict checkpoint loading encountered the newly initialized adapters. The retry verified all original tensors and zero-initialized LoRA B before training. On the original 1,108-word development references, the base scored **44.49%** and steps 250 and 500 tied at **48.38%**. At step 250, substitutions and deletions fell from 404 to 303, while insertions rose from 89 to 233. One capped repetition accounted for 126 of the checkpoint's 536 errors. The core decode was cancelled. [November 6 pilot and aggregate results](nemotron-transcribe-atc-pilot-2026-11-06.md#completed-development-measurements)

**The P4-style curriculum produced the Silver parent.** We restarted from the original Transcribe base and weighted dataset draws at 80% Silver and 20% English. The audit admitted 377,400 Silver clips (290.34 hours) and 90,069 English clips (314.72 hours). Training used eight A100s, BF16 and the same LoRA rank and alpha, with the ASR encoder branch, its normalization and the modality projection trainable. The timestamp head and the other encoder branches stayed frozen. Silver used 2,048 packed tokens per GPU and a peak learning rate of `1e-4`.

Sampler replay on resume grew long enough to exhaust the job time limit. The recovery optimized sequence packing while preserving the sampled batches and fixed a duplicate restore when the sampler and iterator shared state. We carried the verified **step 9,000** checkpoint into December. It scored **28.80%** on reviewed development and **2.04%** on the English guard, against **43.21%** and **1.70%** for the December base rescore. The original Silver schedule targeted 20,000 updates. Its planned Gold/English phase was held after an overlap audit. [P4-style curriculum](nemotron-transcribe-p4-curriculum-2026-11-07.md) · [Sampler recovery and audit](../scripts/nemotron-transcribe-recovery-2026-11-16/README.md) · [December rescore](atc-rasr-transcribe-briefing-2026-12-10.md#nemotron-transcribe-experiments)

## December Gold and synthetic adaptation

The first refinement started from the merged Silver step 9,000 model. It drew equally from human-accepted Gold and screened Magpie synthetic speech. The Gold pool held **1,032 clips (69.34 minutes)**. The synthetic pool held **15,080 waveforms (22.17 waveform-hours)** from 7,540 utterances rendered in clean and radio versions. An audit protected development and the core through source and audio checks and filtered synthetic pairs with exact or eight-word held-out text matches. The initial refinement used 4,096 packed tokens globally, a peak learning rate of `1e-5` and 500 updates. The later targeted and coverage phases used `3e-6` with fresh LoRA and optimizer state from their respective merged parents. [December experiment record](atc-rasr-transcribe-briefing-2026-12-10.md#nemotron-transcribe-experiments)

| Phase | Reviewed dev WER | English guard WER | Core WER |
| --- | ---: | ---: | ---: |
| Original Transcribe base, December rescore | 43.21% | 1.70% | 44.90% |
| Silver/English, step 9,000 | 28.80% | 2.04% | — |
| 50% Gold / 50% Magpie, step 500 | 20.47% | 1.93% | 18.93% |
| Resume the same mixture, step 750 | 20.83% | 1.89% | — |
| Resume the same mixture, step 1,000 | 20.65% | 2.08% | — |
| 50% Gold / 40% background synthetic / 10% targeted synthetic, step 100 | 20.29% | 1.93% | 18.74% |
| **Extend the established 50/40/10 pools, step 1,500** | **17.48%** | **1.97%** | **17.50%** |
| Expand the targeted pool by 4,354 waveforms, step 1,500 | 17.57% | 2.00% | — |
| Replay the historical Parakeet final mix, step 1,500 | 15.76% | 2.19% | 17.73% |

The original continuation kept its `1e-6` learning-rate floor. Steps 750 and 1,000 both trailed step 500 on development, so step 500 stayed the parent. The next run added **550 targeted synthetic waveforms** to the third source. Its first smoke attempt stopped before any update because the batch-accounting callback ran before the iterator had materialized a batch. The repaired callback observed materialized batches and recorded exposure after successful updates. Steps 100 and 500 tied at 20.29% on development, so step 100 advanced. The full 500-update run saw every Gold and targeted waveform and **44.46%** of the background pool. Those coverage figures describe the full run, while the selected checkpoint came from update 100. [December experiment record](atc-rasr-transcribe-briefing-2026-12-10.md#nemotron-transcribe-experiments)

### Longer training and a matched pool expansion

The two 1,500-update arms began at the same targeted step-100 parent and used the same 50/40/10 sampler weights. The control kept the 550-waveform targeted pool. The expanded arm added 4,354 screened waveforms from voice, recovered-name, numeric and fresh contrast collections, bringing its targeted pool to 4,904. The expanded arm led by one development error at both 250 and 750 updates. At 1,500, the control finished at **193/1,104 errors** and the expanded arm at **194/1,104**. The control had seen 88.49% of its background waveforms and every targeted waveform. The expanded arm had seen 67.13% of its enlarged targeted pool. Only the development winner was decoded on the core. The endpoint favored the established pool by one word error in a single-seed comparison. [Matched expansion result](atc-rasr-transcribe-briefing-2026-12-10.md#nemotron-transcribe-experiments)

### Radio rendering and replay of the Parakeet mix

The radio ablation compared two renderings of the same **299 synthetic utterances (34.37 minutes)** while holding the shared Gold and synthetic pools fixed. Baseline radio scored **17.57%** on development and Gold-profiled radio **17.84%**, with **1.93%** English WER for both. The incumbent remained at 17.48% on development, so neither radio arm advanced to a core decode. [Radio ablation summary](atc-rasr-transcribe-briefing-2026-12-10.md#nemotron-transcribe-experiments)

The Parakeet replay started from the **17.50% Transcribe checkpoint** and reused the data and sampler weights from the historical Parakeet specialist's final stage. It drew **63%** from 8,401 real or simulator rows, **27%** from 798 Gold clips and **10%** from 5,924 synthetic waveforms. Transcribe development errors fell from **193 to 174**, while English guard errors went from **52 to 58**. On the core, the replay added 74 substitutions and removed 12 deletions and 30 insertions, for **32 additional errors** overall. Each model hit the output cap on one core clip. The replay measures a transfer of the final training mix onto the Transcribe lineage. [Historical Parakeet training mix](atc-final-confirmation-2026-11-30.md#training-datasets-rasr-v1-versus-our-winning-checkpoint) · [Replay result](atc-rasr-transcribe-briefing-2026-12-10.md#nemotron-transcribe-experiments)

| Transcribe checkpoint on the fixed core | Substitutions | Deletions | Insertions | Total errors | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Established Gold and synthetic mix, step 1,500** | **1,446** | **373** | **605** | **2,424** | **17.50%** |
| Historical Parakeet mix replay, step 1,500 | 1,520 | 361 | 575 | 2,456 | 17.73% |

The 17.50% checkpoint remains the strongest verified Transcribe result on the fixed core. RASR Parakeet v1 scored 15.02% on the same references with its native beam-16 decode, 344 fewer word errors. The development and core reversal on the replay is a reason to measure future substitutions on fresh, recording-disjoint audio. [Fixed-core comparison](atc-rasr-transcribe-briefing-2026-12-10.md#results-on-the-fixed-atco2-core)
