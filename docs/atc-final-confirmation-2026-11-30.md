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

## Total synthetic data in the winning lineage

Across the two targeted synthetic stages, **6,642 utterances were generated and 3,292 were admitted to the training pools**. The admitted total is **3,268 Magpie utterances and 24 Qwen utterances**.

| Batch | Generated utterances | Admitted utterances | Clean/radio training samples | Unique audio hours |
| --- | ---: | ---: | ---: | ---: |
| Initial Magpie + Qwen pilot | 642 (600 Magpie + 42 Qwen) | 330 (306 Magpie + 24 Qwen) | 660 | 0.3970 |
| Magpie expansion | 6,000 | 2,962 | 5,924 | 3.5404 |
| **Total** | **6,642** | **3,292** | **6,584** | **3.9375** |

Counting both clean and radio versions gives **7.8750 audio hours**; those versions are transformations of the same source utterances, not additional independent utterances. Counts refer to synthesized utterance IDs, not unique text strings: the Qwen pilot reused contexts across voices/conditions. These are admitted pool sizes, not a count of optimizer draws or a guarantee that every example was sampled before the selected checkpoint.

The first 330 utterances entered the parent model's pilot stage. The final stage used the new 2,962-utterance pool, not a merged 3,292-utterance pool. Other historical generation experiments are outside this winning-lineage count.

## Training datasets: RASR v1 versus our winning checkpoint

The comparator here is the exact pinned **RASR Parakeet v1** model evaluated above, not RASR v2. Both start from pretrained Parakeet TDT 0.6B v3; the table describes subsequent adaptation data, not the base model's entire pretraining corpus. RASR entries are publisher-reported; ours come from frozen training contracts and verified admission manifests.

| Dataset component | RASR Parakeet v1 | Our winning lineage |
| --- | --- | --- |
| Public ATC / simulator speech | `jlvdoorn/atco2-asr` train (~446 clips) and `jlvdoorn/atco2-asr-atcosim` train (~10k clips), both weighted 10×. | Filtered versions of the same two sources: **8,401 rows / 9.7583 h**, comprising 8,022 ATCO2+ATCOSIM rows and 379 ATCO2 rows. There are **8,022 distinct PCM identities**; 379 repeated rows are retained in the recipe. These pools include human simulator speech and must not all be described as operational radio recordings or human-accepted Gold. |
| Additional human-accepted Gold | No separate project Gold pool reported. | **798 Gold TRAIN clips / 54.458 minutes**, used in recovery and both synthetic adaptation stages. This is separate from the 75-minute evaluation package. |
| Synthetic ATC | A **200,000-row RadioTalk noisy subset**, with Tada TTS. Exact unique underlying utterance count and selected-subset hours are unverified. | **3,292 admitted synthesized utterances across two stages**, comprising 3,268 Magpie and 24 Qwen; **3.9375 unique hours / 6,584 clean-radio samples**. No RadioTalk data enters this winning lineage. |
| General-English replay | No separate general-English replay corpus reported in the v1 adaptation recipe. | Audited **90,070-clip / 314.7212-hour English replay pool** available in the recovery and initial pilot stages. **No English replay in the final ATC-only stage.** Pool hours are not the amount actually consumed by the optimizer. |
| Final mixing | RadioTalk weight 1; each public real-data source weight 10. | **63% real ATC / 27% Gold / 10% new synthetic**, by sampling probability. |
| Additional real-data experiments | This comparison does not include v2's later US tower adaptation. | The separate extra-Jacktol experiment was not selected and is not an ancestor of the winning checkpoint. The older broad Silver/P4 training branch is also not in this lineage. |

RASR source and recipe: [pinned model card](https://huggingface.co/twangodev/rasr-parakeet-v1/blob/1faf953af2f07946566ff426e4609d0325f61b33/README.md). The [RadioTalk noisy card](https://huggingface.co/datasets/twangodev/radiotalk-us-audio-tada-noisy) defines rows as clean-turn/channel-variant pairs, so **200,000 noisy rows cannot be equated with 200,000 unique utterances**. Its channel simulation includes pink noise over a broader SNR range and additional radio effects; our new batch uses a simpler 300–3,400 Hz bandpass and Gaussian noise at 20/25/30 dB SNR. This is a recipe difference, not proof of which effects caused the WER difference.

There is an unresolved generator-attribution discrepancy: the RASR model card names Llama 3.2 for text, while the [linked RadioTalk clean dataset metadata](https://huggingface.co/datasets/twangodev/radiotalk-us-audio-tada-clean) identifies Qwen3-32B-NVFP4. Both identify Tada speech synthesis. We preserve that uncertainty rather than assigning a single verified text generator to RASR's exact selected subset.

Our selected adaptation sequence was: **real-ATC step 45,000 → recovery step 1,250 (20% real / 30% Gold / 50% English) → pilot step 1,500 (40% real / 30% Gold / 20% English / 10% pilot synthetic) → final step 3,000 (63% real / 27% Gold / 10% new synthetic)**. The stages reuse pools and inherit earlier weights; their dataset sizes should not be added as independent hours.

Known source overlap was filtered for our adaptation and removed from the common evaluation package. RASR's exact consumed-example manifest and full model/teacher ancestry remain unavailable. This comparison supports the measured result on the fixed package, not a claim that synthetic quantity alone explains the win or that either model's complete ancestry is certified independent.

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

No deployment, dataset/model release or model promotion was performed. The scheduler was empty immediately after that confirmation job; later follow-up experiments are documented separately.

## Follow-up experiments and English diagnostic

The [follow-up report](atc-synthetic-followups-2026-11-30.md) records the incumbent’s English check and subsequent voice/radio experiments, including negative results. Those completed follow-ups did not improve the incumbent or change the confirmed result above.

## Source attribution

ATCO2 Project Data, ELRA catalogue (http://catalog.elra.info), ISLRN: 589-403-577-685-7, ELRA ID: ELRA-S0484.

This report does not distribute the dataset or model artifacts or grant rights to them.
