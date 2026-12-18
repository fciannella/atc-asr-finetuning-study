# ATC ASR Fine-Tuning Study

Public documentation repository for the ATCO2 and Jacktol ASR adaptation study. It collects the educational article, experiment narrative, frozen result summaries, and a small set of reproducibility scripts without copying the underlying audio, model checkpoints, or internal training manifests.

## Start here

- [How Parakeet broke the 15% WER wall](docs/parakeet-below-15-wer.md) explains how offline readbacks reduced errors from 2,084 to 2,000 on the 75-minute Gold benchmark.

- [Parakeet training and evaluation geography](docs/parakeet-atc-geography-2026-12-18.md) compares Silver hours, the 502-clip annotation batch, Gold evaluation coverage and regional word error rates.

- [December 10 briefing on Parakeet versus RASR and Nemotron Transcribe](docs/atc-rasr-transcribe-briefing-2026-12-10.md) covers the matched benchmark, controlled data experiments and current checkpoints.

- [Project presentation report](docs/atc-asr-project-report.md) explains the RASR result, training datasets and licenses, current experiments, and the path to a model release.

- [Verified 75-minute ATC comparison — November 30, 2026](docs/atc-final-confirmation-2026-11-30.md): selected checkpoint 13.87% WER versus best tested RASR 15.17%; matched inference, synthetic ablations and benchmark limitations.

- [Nemotron Transcribe P4-style curriculum](docs/nemotron-transcribe-p4-curriculum-2026-11-07.md): eight-GPU retry from verified Silver step 7,040; training launcher reached and successor queued.
- [Nemotron Transcribe ATC pilot](docs/nemotron-transcribe-atc-pilot-2026-11-06.md): 500-update pilot completed; development regression and repetitive outputs motivated the two-stage curriculum.

- [Exact ATCO2 training-source overlap audit](docs/atco2-training-overlap-audit-2026-11-06.md) reports only the common 1,269-utterance comparison after excluding known overlap, with confidence intervals and the supporting audio audit.

- [Current evaluation tracker — November 6, 2026](docs/evaluation-tracker.md) collects the community benchmark, Jacktol P2 rerun, checkpoint provenance, split corrections, and remaining work.
- [Training data behind all 12 checkpoints](docs/model-training-data.md) distinguishes internal training records, publisher-reported datasets, synthetic/pseudo-label sources, and unresolved ancestry.
- [N4/P4 release checkpoint comparison](docs/checkpoint-comparison-n4-p4.md) records the selected release artifacts and their evaluation results.
- [Experiment appendix: ordered reading guide](docs/experiments/README.md) organizes the earlier results, including Nemotron Gold refinement, Jacktol curricula, and fresh greedy n-gram comparisons through October 7, 2026.
- [Fine-tuning guide](docs/fine-tuning-guide.md) explains the skill-guided ASR adaptation workflow.
- [Earlier experiments narrative](docs/experiments-and-results.md) preserves the historical account; use the appendix above for updated evidence and comparison boundaries.
- [Fine-tuning blog — concise edition](docs/fine_tuning_blog_1400.md) targets the original 1,400-word editorial limit.
- [Fine-tuning blog — extended edition](docs/fine_tuning_blog_2800.md) retains additional architecture, experiment, and negative-result detail within 2,800 words.
- [Fine-tuning blog — source draft](docs/fine_tuning_blog.md) preserves the unabridged working material.
- [ATCO2 Gold and Jacktol comparison](docs/atco2-jacktol-comparison.md) summarizes the two data contracts and the overlap audit.
- [Experiment narrative](docs/experiment-narrative.md) preserves the longer chronological account.

## Repository layout

```text
docs/       Human-readable articles, policies, and study notes
reports/    Frozen, machine-readable result snapshots
scripts/    Selected data-audit, evaluation, and experiment-selection utilities
```

The report snapshots contain aggregate measurements and experiment metadata. They do not contain audio, transcripts, model weights, credentials, or internal filesystem paths.

## Skills used

The work used two complementary agent skills:

- ASR customization orchestration: <https://github.com/NVIDIA/skills/tree/main/skills/nemotron-asr-finetune>
- NeMo ASR fine-tuning execution: <https://github.com/NVIDIA-NeMo/Speech/tree/main/.claude/skills/nemo-speech-asr-finetune>

The orchestration skill defines the decision process—baseline, cheapest sufficient customization path, data contract, domain evaluation, and forgetting guardrail. The NeMo skill owns checkpoint-aware data preparation, training, checkpoint selection, and standalone evaluation.

## Data and model artifacts

This repository intentionally does **not** redistribute:

- ATCO2 audio or transcripts;
- Jacktol audio or local materializations;
- LibriSpeech or UWB audio;
- NeMo checkpoints, optimizer state, or exported models;
- W&B credentials or raw run storage;
- manifests containing private storage paths.

The planned ATCO2 community release must be obtained from its approved distribution location and license once those details are finalized. Jacktol is available from <https://huggingface.co/datasets/jacktol/ATC-ASR-Dataset> under its upstream terms.

## Reproducibility boundary

The scripts are included as reference implementations. Most accept explicit paths and expect manifests or prediction files that are not committed here. Before running them, recreate the required data under an authorized storage location and inspect each command's `--help` output.

The authoritative metric is standalone normalized WER: lowercase, Unicode diacritic folding, punctuation and symbol removal, and whitespace normalization. Development sets select checkpoints and decoder settings; locked tests are opened only after selection.

## Status

This repository is public. Results and prose remain subject to technical, data-release, and editorial review. Public documentation does not grant a dataset or model license, or mean the planned evaluation-data release is already available.
