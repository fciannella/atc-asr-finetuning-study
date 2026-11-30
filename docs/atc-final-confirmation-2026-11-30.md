# Verified ATC result — 2026-11-30

The development-selected ATC checkpoint scored **13.8690% WER**, below the better tested RASR decoder's **15.1686%**, on the frozen 75.7615-minute evaluation package. The difference is **180 fewer word errors**, **1.2995 percentage points**, or **8.57% relative WER reduction**.

| Model | Decoder | Errors / 13,851 words | WER |
| --- | --- | ---: | ---: |
| Selected ATC checkpoint | Beam 4, prespecified primary | 1,921 | 13.8690% |
| RASR | Beam 4, better tested RASR decoder | 2,101 | 15.1686% |
| Selected ATC checkpoint | Greedy diagnostic | 1,947 | 14.0567% |
| RASR | Greedy | 2,175 | 15.7028% |

The paired 20,000-draw bootstrap over 768 source recordings gives a 95% interval of **0.7467–1.8495 percentage points improvement**. Both model families used the same frozen references, batch size, runtime, scorer and corresponding decoder settings. RASR was evaluated freshly with greedy and beam 4; this is a win against the better of those settings, not an exhaustive search over every RASR configuration or every ASR system.

## Selected checkpoint and training

The selected checkpoint is `synthetic10`, step 3000, from `atc-only-scale-adaptation-2026-11-30-r1`. Its last adaptation stage sampled 63% filtered real ATC, 27% human-accepted Gold TRAIN and 10% admitted synthetic data. That stage used no general-English replay. The parent checkpoint's earlier training history is preserved; this does not claim the model has never seen general English.

The new synthetic batch contained 6,000 generated utterances; 2,962 passed automated dual-recognizer, contrast-pair and audio checks. The admitted set contains 3.5404 unique audio hours, represented as 5,924 clean/radio variants. Original prompt labels were retained. Automated screening is not human verification of every utterance or accent authenticity.

Both 10% and 30% synthetic experiments completed 4,000 updates and all worker checks. The 10% mix selected step 3000 at 141/1,104 development errors (12.7717%). The 30% mix selected step 3000 at 145/1,104 (13.1341%), matching the control's best error count. More synthetic exposure did not help this experiment. RASR still leads on this separate development set at 110/1,104 (9.9638%); the reported win is on the user's larger frozen evaluation package.

Selection was sealed at 10:54:11 UTC before final job 39277044 started at 10:54:17 UTC. The job completed 0:0 at 10:59:15 UTC. Candidate beam 4 was chosen before final inference; the diagnostic greedy result did not change selection.

Model SHA256: `3dbda8aae3a774de34e44214155d75d55fc60ac15e242f21b782c0628ce5065a`

## Evaluation package and evidence

- 1,269 clips, 13,851 reference words, 768 source recordings.
- 72,731,000 frames at 16 kHz: 4,545.6875 seconds / 75.7615 minutes.
- The separate approximately 25-minute extension remains excluded.
- Manifest SHA256: `1c81a09221b9bf968d0978d70f8ddef8d4322767fada81852f668d60f6afef27`.
- Selection SHA256: `eb0aadd59415ba421af928d94373c74fe92c63cdee88874401fe3be8a46dc3c1`.
- Comparison SHA256: `e3968572fe16452607baa57c75d4318a44ff7c45a0c9ff022836e0309f996964`.
- Frozen scorer SHA256: `cc05898d6e8dc243d6a12995799b8bc042216e4e2bf0bccf42f2f1d67e146b96`.

The [aggregate evidence snapshot](../reports/atc-final-confirmation-2026-11-30.json) contains the scores, bootstrap interval, dataset identity, model hashes and verification receipts. Raw predictions, command receipts, audio, manifests and model files remain in the authorized experiment workspace. Both model hashes and every evaluation waveform were rechecked, and all four prediction files were independently aligned and rescored.

## Scope and limitations

This fulfills the numerical goal of going below RASR on this fixed evaluation package. It does not establish a 3–4-point gain, a universal ASR ranking, or performance on unseen operational traffic. The package was inspected in earlier work; known audited overlap was removed, but full model/teacher training ancestry remains unresolved. It must not be described as a new blind holdout. The confidence interval quantifies sampling variation and does not resolve those ancestry limitations.

No deployment, dataset/model release or model promotion was performed. The scheduler was empty after the final job completed.

## Source attribution

ATCO2 Project Data, ELRA catalogue (http://catalog.elra.info), ISLRN: 589-403-577-685-7, ELRA ID: ELRA-S0484.

This report does not distribute the dataset or model artifacts or grant rights to them.
