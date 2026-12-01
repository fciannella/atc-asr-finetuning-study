# Air traffic control speech recognition study

**Presentation brief · December 1, 2026**

## Executive summary

We adapted NVIDIA Parakeet TDT 0.6B v3 for English-targeted air traffic control speech. On the fixed **75.76-minute ATCO2 evaluation package**, our selected checkpoint scored **13.8690% word error rate (WER)** against **15.1686% for RASR Parakeet v1**. That is **180 fewer word errors**, a **1.2995-point** absolute improvement and an **8.57% relative** reduction. RASR v1 remains ahead on our separate small development set. The completed follow-ups have yet to show a further WER gain. [Verified head-to-head](atc-final-confirmation-2026-11-30.md) · [Follow-up results](atc-synthetic-followups-2026-11-30.md)

The winning recipe combined overlap-filtered public ATC and simulator speech, a distinct human-accepted Gold training set, and a small share of targeted synthetic speech. We selected the checkpoint on development data and evaluated both systems on the same frozen recordings, references, runtime, normalization and decoder settings. A public weights release is **not cleared**. The public research report and the proposed licensed evaluation package have separate scopes from model-weight distribution.

## 1. What we measured

| Evaluation | Our checkpoint | RASR Parakeet v1 | Interpretation |
| --- | ---: | ---: | --- |
| Frozen ATCO2 core, beam 4 | **13.8690%** (1,921 / 13,851) | 15.1686% (2,101 / 13,851) | Primary head-to-head. Improvement of 1.2995 WER points. |
| Same ATCO2 core, greedy | **14.0567%** (1,947 / 13,851) | 15.7028% (2,175 / 13,851) | The advantage also appears at matched greedy decoding. |
| Separate development set, beam 4 | 12.7717% (141 / 1,104) | **9.9638%** (110 / 1,104) | 100 clips from 75 source recordings. Used for development and selection. |
| LibriSpeech test-clean diagnostic, beam 4 | **4.7259%** (125 / 2,645) | 13.6106% (360 / 2,645) | 128 clean read-speech clips. Informational English check. |

The ATCO2 comparison used 1,269 clips from 768 source recordings. We selected `synthetic10`, step 3000, and its beam-4 decoder before benchmark inference. RASR was run freshly with greedy and beam 4. Its beam-4 score was the better of those two tests. The paired 20,000-draw bootstrap grouped clips by source recording and placed the ATCO2 improvement at **0.7467–1.8495 percentage points** with 95% confidence. Independent verification checked all four prediction cells, both checkpoint hashes and all 1,269 waveforms. This is a head-to-head result for RASR **v1** and the tested decoders on this package. [Verification and checkpoint identity](atc-final-confirmation-2026-11-30.md) · [Aggregate evidence](../reports/atc-final-confirmation-2026-11-30.json)

Older results near 20% involve different checkpoints, evaluation packages or decoding protocols. Treat those as historical context and use the matched 1.2995-point difference in the presentation. The ATCO2 package was inspected in earlier work. The exclusion audit reduces known overlap within its coverage, with residual uncertainty about complete training and teacher ancestry. The English check covers a small clean subset and gives no estimate for multilingual or noisy operational traffic. [Overlap audit](atco2-training-overlap-audit-2026-11-06.md) · [English diagnostic](atc-synthetic-followups-2026-11-30.md#english-check-of-the-incumbent)

## 2. How we got to the winning checkpoint

| Stage | Selected checkpoint | Adaptation recipe |
| --- | ---: | --- |
| Real ATC adaptation | 45,000 steps | Adapted pretrained Parakeet TDT 0.6B v3 on filtered public ATC and ATCOSIM speech. |
| Recovery with Gold and English | 1,250 steps | 20% filtered public ATC/simulator, 30% human-accepted Gold TRAIN, 50% general-English replay. |
| First targeted synthetic pilot | 1,500 steps | 40% filtered public ATC/simulator, 30% Gold TRAIN, 20% English replay, 10% pilot synthetic. |
| Final ATC-focused stage | **3,000 steps** | **63% filtered public ATC/simulator, 27% Gold TRAIN, 10% new synthetic**. The final sampler used only these three sources. |

Percentages are sampling probabilities. Each stage inherits its parent’s weights, so pool hours across stages overlap. The final-stage matched control reached 145 development errors. The 10% synthetic arm reached 141. The 30% arm reached 145. This supports the selection of the tested 10% recipe. Only the selected model was confirmed against RASR on the 75-minute core, so the contribution of each individual intervention to the full 1.2995-point advantage remains unquantified. [Training recipe and verified comparisons](atc-final-confirmation-2026-11-30.md#selected-checkpoint-and-training)

The improvement combines domain adaptation, label quality and experiment design. We filtered known evaluation overlap, separated Gold TRAIN from the evaluation package, targeted ATC error families and selected the checkpoint before the final comparison. The final arm had no general-English replay. Its earlier stages did, and the original multilingual Parakeet pretraining is inherited. P4/N4, the older broad Silver branch and the extra Jacktol comparison are outside the selected checkpoint’s lineage. [Winning lineage and RASR data table](atc-final-confirmation-2026-11-30.md#training-datasets-rasr-v1-versus-our-winning-checkpoint)

### What changed after P4

P4’s historical score was **20.16% WER** on the 1,269-clip common test. Its Silver parent was selected on a validation manifest containing 528 of those clips. The Gold stage also trained on the 234 clips now tracked as the extension. The later Gold-heavy restart, P-G2, began from original pretrained Parakeet with 85% Gold TRAIN and 15% LibriSpeech replay. It reduced development WER from **50.81% to 33.30%** at 1,000 steps under that experiment’s English guard. A later P-G2 checkpoint improved development WER further but failed the guard. The P-G2 evaluation ended at development and does not establish a head-to-head result with P4. The winning branch began with 45,000 steps of filtered ATC and simulator adaptation before adding Gold and synthetic speech. [P4 benchmark and overlap correction](community-atc-benchmark-2026-11-06.md) · [Gold restart evidence](parakeet-gold-synthetic-2026-11-16.md)

### Synthetic speech

We built fictional ATC contrast pairs for operator names, digit sequences, number renderings, phonetic identifiers, approach reports and short clearances. Gold TRAIN vocabulary and generic phrase templates supplied the inputs. Evaluation references, hypotheses, recorded audio and their exact identifiers were excluded from generation. The winning expansion synthesized four stock Magpie voices and derived clean and radio-style versions with a 300–3,400 Hz bandpass and Gaussian noise at 20, 25 or 30 dB SNR. Audio and recognizer checks retained the original prompts as labels, with both members of a pair required to pass. These are automatically checked labels. [Synthetic inventory and methodology](atc-final-confirmation-2026-11-30.md#total-synthetic-data-in-the-winning-lineage)

| Batch in the winning lineage | Generated | Admitted source utterances | Clean/radio training rows |
| --- | ---: | ---: | ---: |
| Initial Magpie and Qwen pilot | 642 | 330 (306 Magpie, 24 Qwen) | 660 |
| Magpie expansion used in the final stage | 6,000 | 2,962 | 5,924 |
| **Total** | **6,642** | **3,292** | **6,584** |

The admitted pools contain approximately 3.94 unique source audio hours, or 7.88 hours counting both variants. The first 330 utterances enter through the parent checkpoint. The final stage uses the new 2,962-utterance pool. These are inventory counts and do not enumerate individual optimizer draws. Qwen contributed 24 admitted utterances to the winning lineage. Later larger Qwen experiments did not replace the incumbent. [Synthetic follow-ups](atc-synthetic-followups-2026-11-30.md)

## 3. Datasets and rights

### Our checkpoint and benchmark

| Asset | What we used | License or evidence needed |
| --- | --- | --- |
| NVIDIA Parakeet TDT 0.6B v3 | Pretrained base checkpoint. The publisher names Granary and NeMo ASR Set 3.0 among its base training datasets. | The published checkpoint is CC BY 4.0. Preserve NVIDIA attribution, the license, and an indication of changes for a release relying on that grant. Rights for subsequent adaptation inputs require their own review. [NVIDIA model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) · [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en) |
| Filtered public ATC and ATCOSIM | 8,401 manifest rows / 9.7583 h, from `jlvdoorn/atco2-asr-atcosim` and `jlvdoorn/atco2-asr`. The 8,022 distinct audio identities include simulator recordings of human speech. The additional 379 rows duplicate audio already in the combined source. | The original ATCOSIM terms permit R&D, including commercial R&D, and internal redistribution with the notice. They give corpus distribution permission to ELRA and subsidiaries. The ATCO2 project describes its public one-hour sample as an English ATC ASR development/evaluation resource for research. Confirm exact pinned split terms and any direct permissions. A Hub mirror or companion software license is insufficient to establish rights for these recordings or trained weights. [ATCOSIM rights holders’ terms](https://www2.spsc.tugraz.at/databases/ATCOSIM/DOC/license.txt) · [ATCO2 project terms](https://atco2.org/data) · [Combined mirror](https://huggingface.co/datasets/jlvdoorn/atco2-asr-atcosim) · [ATCO2 mirror](https://huggingface.co/datasets/jlvdoorn/atco2-asr) |
| Human-accepted Gold TRAIN | 798 clips / 54.458 min in the recovery, pilot and final stages. Derived from ELDA/ELRA ATCO2. | The executed ELDA agreement and any amendments or direct permissions govern the licensed source. Confirm rights for training, use of derived vocabulary, and the contemplated distribution of weights. The sample license below addresses the evaluation package. [ATCO2 project](https://atco2.org/data) |
| English replay and diagnostic | Earlier replay pool of 90,070 crops / 314.7212 h, all from LibriSpeech `train-clean-360` in the verified per-shard source metadata. The English diagnostic uses a separate `test-clean` subset. | OpenSLR publishes LibriSpeech under CC BY 4.0. Include its attribution in the release review. [OpenSLR SLR12](https://www.openslr.org/12) |
| Magpie and Qwen synthetic audio | Hosted Magpie stock voices for most admitted speech. Qwen3-TTS VoiceDesign and Base with fictional voices contributed a small pilot subset. | Qwen publishes the two model variants under Apache 2.0. For Magpie, confirm the terms and entitlement of the actual hosted generation route and any rights over training on and distributing results derived from its outputs. NVIDIA’s published API Trial Terms address generated content and impose restrictions if that agreement applies. The self-hosted pilot has a separate platform and model license context. [Qwen VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) · [Qwen Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) · [NVIDIA API Trial Terms](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf) · [NVIDIA Magpie container terms](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/containers/magpie-tts-multilingual) |
| ATCO2 core evaluation package | 1,269 cropped 16 kHz mono PCM WAVs and one repackaged metadata CSV. Human-accepted transcripts were normalized. 4,545.6875 seconds / 75.7615 minutes. Contains recorded human voices and provenance metadata. | Release decision for the package uses **NVIDIA Sample Data License (2025.10.22) [FINAL].docx**, with the approved copy and distribution link to be attached and verified. The stated use is internal evaluation and testing. Exact source attribution is required. [ATCO2 source](https://atco2.org/data) · [Package and overlap evidence](atco2-overlap-removed-release-2026-11-13.md) |

The approved intended-use wording for the evaluation package is “For internal evaluation and testing of NVIDIA technologies on Air Traffic Control speech, subject to the accompanying NVIDIA Sample Data License.” Package release requires the matching card, approved license attachment and refreshed checksum for the complete archive. The data payload was verified independently. Its metadata CSV SHA-256 is `aa0047a5382a1ef0673622298dd45c45c495ab8f3b2db50dfdf38ec0284156ca`. The benchmark manifest SHA-256 is `1c81a09221b9bf968d0978d70f8ddef8d4322767fada81852f668d60f6afef27`. These identify different artifacts. [Evaluation identity](atc-final-confirmation-2026-11-30.md#evaluation-package-and-evidence)

Filtering removed annotated crosstalk, non-English segments, unaccepted transcripts, invalid crop boundaries and empty normalized references. The original candidate evaluation set contained 1,908 segments. The public ATCO2 and Jacktol audits excluded an additional 639, leaving the 1,269-clip benchmark. The proposed 25-minute extension contained 393 clips before exclusions and 234 clips or 14.8796 minutes afterward. Those surviving clips were previously used for P4/N4 training. The extension remains outside the benchmark and the proposed core release. English-targeted filtering and human acceptance allow residual mixed-language speech and transcript errors. [Overlap-removed evaluation package](atco2-overlap-removed-release-2026-11-13.md)

### RASR Parakeet v1

RASR v1 starts from the same Parakeet architecture and reports a 200,000-row noisy RadioTalk subset synthesized with Tada, plus public ATCO2 and ATCO2+ATCOSIM training sources weighted 10× each versus RadioTalk’s 1×. Its public RadioTalk data card describes rows as utterance/channel-variant pairs. The unique underlying utterance count and selected-subset hours are unavailable. RASR’s v1 checkpoint and both public RadioTalk audio variants are labeled under the Llama 3.2 Community License. The v1 model card names Llama 3.2 as the text generator. The linked dataset metadata names Qwen3, so the selected subset’s exact generator lineage remains unresolved. This project did not use RadioTalk or RASR weights for adaptation. The historical fixed-core comparison ranked v1 ahead of v2, at 15.68% versus 17.33%. V2 added 28.8 hours of US tower speech and was outside the later fresh matched-decoder run. [Pinned RASR v1 model card](https://huggingface.co/twangodev/rasr-parakeet-v1/blob/1faf953af2f07946566ff426e4609d0325f61b33/README.md) · [Noisy RadioTalk](https://huggingface.co/datasets/twangodev/radiotalk-us-audio-tada-noisy) · [Clean RadioTalk](https://huggingface.co/datasets/twangodev/radiotalk-us-audio-tada-clean) · [Historical v1/v2 comparison](community-atc-benchmark-2026-11-06.md)

## 4. Can we release the model eventually?

**Possibly, after a separate rights and release decision for the exact checkpoint.** The starting weights have a published CC BY 4.0 grant. The selected checkpoint also inherits training from the filtered public ATC and simulator sources, licensed ELDA Gold TRAIN, English replay and the Magpie/Qwen pilot. The base license and the settled evaluation-package license do not establish a public release grant for those downstream weights. The rights holders’ ATCOSIM notice addresses use and corpus redistribution. It leaves the proposed distribution of model weights unresolved. The actual internal or enterprise entitlement for hosted Magpie must also be identified before interpreting any public terms as binding on this run. [Parakeet model license](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) · [ATCOSIM terms](https://www2.spsc.tugraz.at/databases/ATCOSIM/DOC/license.txt) · [NVIDIA service terms](https://developer.nvidia.com/legal/terms)

The release decision should bind the exact checkpoint hash, intended audience, usage and distribution channel. The evidence package should include the executed ELDA terms and any amendments covering Gold adaptation, the ATCOSIM and research-sample release analysis, the terms of the actual Magpie route, the Qwen and LibriSpeech notices, and the internal model release decision. Recorded human voices and transcripts also warrant the applicable privacy and memorization review. If the existing lineage cannot be cleared, a separately trained checkpoint starting from public Parakeet with explicitly cleared data and synthesis terms is a viable release path. That new checkpoint would need its own verification and WER confirmation.

## 5. What we tried after the win

| Follow-up | Verified outcome |
| --- | --- |
| Matched 326-text Qwen and stronger radio branches | 146 and 144 development errors versus 145 matched control and 141 incumbent. |
| Stronger radio on the full synthetic pool | 143 errors versus 145 matched control and 141 incumbent. |
| Gentler learning rate on the full pool | Radio 144 versus 140 matched control and 141 incumbent. The one-error control difference did not establish an additional gain. |
| Full-pool Qwen substitution | 1,802 Qwen utterances with 1,160 unchanged Magpie fallbacks. Voice arm scored 144 versus fresh control 140. General-English scores were similar. |
| 4-gram LM with the 12,000 new synthetic texts | 139 versus 141 development errors, then **14.5044% versus 13.8690%** on the core. The LM added 88 errors, driven by more deletions. |

These results favor testing broader phrase coverage with the same synthetic sampling weight. They give no measured extra WER gain from stronger noise, a Qwen substitution or the tested LM configuration. [Follow-ups and full comparison tables](atc-synthetic-followups-2026-11-30.md)

### Work in progress

The active experiment has a frozen inventory of 12,000 distinct fictional texts in 6,000 pairs. It expands from four to twelve contexts per family. The comparison keeps 63% public ATC/simulator, 27% Gold and 10% synthetic sampling fixed. Its treatment changes the contents of the synthetic pool. Both arms continue from the incumbent for 2,000 updates. The new pool requires complete pairs, two recognizers, waveform checks, at least 3,000 admitted new utterances and family and voice coverage thresholds. Any qualifying development gain must replicate at fixed endpoints with seed 43 before the core is evaluated. [Broader text experiment protocol](atc-synthetic-followups-2026-11-30.md#active-follow-up-broader-atc-text-coverage)

At the December 1, 07:10 UTC snapshot, 9,245 of 12,000 hosted utterances had completed receipts. All recorded failures had been reconciled with completed receipts. Full dual-recognizer admission is pending for that cohort.

The separate quality diagnostic found that exact-value notation such as spoken thousands versus numerals can cause false disagreement. Across 2,643 complete early pairs, the diagnostic increased Whisper pair agreement from **1,047 to 1,388**. An audio-only Canary check agreed on 82 of 120 recovered pairs sampled from an earlier prefix. The value-preserving comparison is staged as a separate diagnostic. The original admission rules, training labels and WER scorer are still in use. Any effect on WER will require a training comparison.

The active run uses remote Magpie and Whisper services. Their GPU allocation is controlled by the service and is not visible from the client. Hosted generation measured 21.76 completed utterances per minute over 400 consecutive utterances. Median time from the final synthesis attempt to source was 3.29 seconds, local audio preparation 0.025 seconds, and the two Whisper checks 2.70 and 0.51 seconds. The shared two-second request-start interval caps synthesis at 30 attempts per minute. The window needed 455 attempts for 400 utterances.

Self-hosted Magpie NIM 1.10.1 used the same 96 texts and four stock voices in each timed configuration. Independent verification checked the completed waveforms and the two replicas' device assignments.

| Configuration | Synthesis and file writing |
| --- | ---: |
| One A100-SXM4-80GB, one concurrent request | 146.94 utterances/min |
| One A100-SXM4-80GB, eight concurrent requests | 149.96 utterances/min |
| Two A100-SXM4-80GBs on two nodes, eight concurrent requests per replica | **267.84 utterances/min** |

The two-node run completed two 48-utterance shards in **21.51 seconds**, a **1.79×** speedup over the one-A100, eight-request run. Each shard covered all six families and four voices. The wall clock includes coordination and file writing. Model startup and quality control are outside that timing. Each replica ran as an independent inference process after the original two-task MPI environment caused model loading to fail.

Local output differed from hosted output at the waveform level. In a separate one-A100 clean-audio diagnostic, both recognizers agreed on **12 of 48 complete pairs for A100 output and 11 of 48 for hosted output**. Five pairs passed only with A100 output and four passed only with hosted output. In that pilot a standalone Whisper worker checked clean clips at 109 per minute with an existing service connection. A prior Qwen job generated 2,544 new utterances on eight A100s in 40 minutes before independent QC. [Qwen experiment](atc-synthetic-followups-2026-11-30.md#completed-full-pool-qwen-experiment)

A follow-up on the actual 96 two-A100 outputs timed the quality stages. Clean and radio preparation took 1.31 seconds. A single reused Whisper client checked both variants in **108.39 seconds** with zero retries, or **53.14 fully checked utterances per minute** at that stage. Canary checked 192 clean clips from both backends in a 99-second one-A100 job. Both recognizers agreed on **11 of 48 complete pairs per backend** under the strict comparison and **15 of 48 per backend** under the separate exact-value comparison. The strict screen retained four pairs unique to each backend. Equal aggregate counts on this small sample leave uncertainty about full-pool yield and WER. Each timing covers a specific stage. The A100 pilots were separate from the active hosted training-data batch.

Repeating the two-variant Whisper check with four reused clients reached **219.59 utterances per minute**, and six reached **252.21 per minute**. Both repeats processed all 192 waveforms without retries and preserved all 192 strict agreement decisions from the one-client run.

The separate two-A100 run generated **all 12,000 frozen prompts in 48 minutes 23 seconds**, averaging **248 utterances per minute** over the full Slurm allocation. This covers raw synthesis, startup and file writing. It excludes cleaning, radio preparation and both recognizer checks. Rebuilding the clean and radio variants on the cluster matched all **24,000 WAVs** to the local Whisper inputs by both PCM and file SHA-256. An independent audit then read all **36,000 raw and prepared waveforms** and checked **24,000 Whisper receipts**. The hosted run continues as the original comparison.

Early Canary inference checked 8,939 clean clips in 8 minutes 47 seconds on four A100s. The full eight-A100 job revalidated those receipts and completed the remaining 3,061 clips. The strict screen retained **2,974 utterances**, 26 below the required minimum. The separate exact-value screen retained **3,992 utterances in 1,996 complete pairs** and passed every family and voice threshold. It accepts equivalent altitude and QNH formatting while preserving the values, training labels and WER normalization. The resulting training pool independently verified **7,984 clean and radio waveforms**, totaling 758.85 minutes across both versions.

The matched comparison was resubmitted on December 1 at 06:09 UTC. The first preparation job stopped because two storage paths to the same audio resolved differently inside the container. A cluster probe confirmed file identity for all 7,984 paths. The retry passed preflight with byte-identical training manifests. The control pool has **2,962 synthetic utterances and 5,924 WAVs**. The treatment adds the **3,992** newly admitted utterances for a total of **6,954 utterances and 13,908 WAVs** in the same 10% synthetic sampling budget.

By 07:10 UTC, both eight-GPU arms had completed all 2,000 updates. Independent verification rescored the development results and rehashed both arms' checkpoints.

| Model | Selected beam-4 checkpoint | Development errors / 1,104 words | Clean English errors / 2,645 words |
| --- | ---: | ---: | ---: |
| Incumbent | 3,000 | **141 (12.77% WER)** | 125 |
| Fresh control | 500 | 143 (12.95%) | 123 |
| Expanded synthetic pool | 1,000 | 142 (12.86%) | 130 |

The expanded pool reduced development WER by 0.09 points versus the fresh control. The paired 95% interval for treatment minus control spans −0.82 to +0.65 points. The incumbent was one error better, so the treatment missed the requirement to beat both baselines. The comparison ended before second-seed replication or 75-minute confirmation. The incumbent retains the verified **13.8690%** core result.

On the development error audit, the treatment had 28 number, 17 callsign or place, and nine phonetic-alphabet errors. RASR had 14, seven and four in the respective categories. Those three categories account for 29 of the 32 development errors separating the treatment and RASR. These are heuristic categories on the 100-clip development set.

A separate synthetic-only screen checked **4,352 clean and radio WAVs from 1,088 complete pairs** in four callsign-related families. The incumbent missed the intended callsign on **26 renditions across 21 pairs**. The pool had already passed dual-recognizer checks on clean audio and a Whisper check on the radio versions. The low miss count describes that filtered pool and shows how few examples it offers for targeted replay of incumbent callsign errors.

A second diagnostic compared archived Magpie and Qwen clean audio on the same **1,278 synthetic utterances** from 639 pairs. The incumbent missed 9 Magpie callsigns and 32 Qwen callsigns. It missed both renditions on six texts, Qwen alone on 26 and Magpie alone on three. The largest difference was in phonetic identifiers, with 23 misses on Qwen and six on Magpie. This measures difficulty for the current recognizer on the verified synthetic pool. The completed full-pool Qwen training experiment still scored 144 development errors versus 140 for its control and 141 for the incumbent. The two findings motivate selective sampling of difficult phonetic examples and a fresh matched comparison before any WER claim.

The resulting follow-up synthesized **1,232 fictional digit and phonetic prompts in 616 complete pairs** in 28m07s on eight A100s. The audit checked all 3,696 raw, clean and radio waveforms. Whisper and Canary agreed on both members of **187 complete pairs** on clean audio. The same-text comparison found **six independently checked pairs** for which the incumbent read both Magpie callsigns and missed at least one Qwen callsign. All six were phonetic pairs. This batch yielded too few hard pairs to justify a standalone training run.

The separate hosted cohort completed **12,000 of 12,000 utterances** on December 1. One rate-limited utterance was recovered on the original route after the synthesis workers stopped and a cooldown elapsed. Cached receipt validation passed, and all 12,000 utterances were staged on the cluster. Early Canary verified all **10,091** inputs in its staged snapshot. Among the 5,045 complete pairs in that snapshot, the strict comparison retained **2,556 utterances** and the separate exact-value comparison retained **3,424**. The full audit verified **36,000 waveforms** from **19.7954 source hours**. Eight-GPU Canary job `39331284` completed successfully and verified receipts for all 12,000 clean waveforms without references. The original strict screen admitted **3,028 utterances in 1,514 complete pairs**, producing **6,056 clean and radio training waveforms** from **4.8575 source hours**. All family and voice coverage gates passed. The separate exact-value diagnostic counted 4,052 agreeing utterances. Training uses the original strict pool. The fresh control contains 2,962 previous utterances. The treatment combines them with the 3,028 new utterances for **5,990 total**, at the same 10% synthetic sampling weight. Both arms share the 63% real ATC and 27% Gold TRAIN mix, incumbent initialization and 2,000-update schedule. The matched job chain was submitted on December 1. Development scoring and replication determine whether the treatment advances to the 75-minute benchmark.

An independent N-best diagnostic reproduced the incumbent’s **141 errors on 1,104 development words** at beam 4. At beam 16 the native first choices had 145 errors, while choosing the lowest-error candidate with access to the references gave **98 errors**. This is **3.89 points of development headroom** relative to beam 4, measured with a reference-based selector. Wider beam search by itself added four errors. The first eight alternatives within that beam-16 decode contained 45 of the 47 errors recoverable relative to its native first choice. The eight-A100 extraction completed successfully with all eight shards from **7,670 checked synthetic waveforms** for a reranker fit with synthetic labels only. Its coefficients and selection settings were sealed before development scoring. The chosen fit left the native first choice unchanged on both synthetic validation and development. It scored **145 errors on 1,104 development words**, compared with **141 for the incumbent beam 4** and **155 for confidence-weighted consensus**. Independent verification agreed. The experiment stopped at development and left the 75-minute result unchanged.

A follow-up reranker recognized edit types such as written digits, spelled numbers and phonetic words. It reduced errors on held-out synthetic speech from **337 to 333** across 23,514 words. On reviewed development it changed zero choices and stayed at **145 errors**, versus **141 for the incumbent**. A separate formatting diagnostic reduced the incumbent’s development count from 141 to 137 and RASR v1’s from 110 to 108. It used the same number-rendering and spelling conversions for both systems and their references. These conversions accounted for two of the 31 errors separating the systems. Official scoring remains unchanged.

A further three WER points on the frozen 13,851-word core requires **416 fewer word errors** than the incumbent, to at most **10.8656%**. Four points requires **555 fewer word errors**, to at most **9.8621%**. The development audit assigns 58 incumbent errors to numbers, callsigns or places, phonetics and ATC command terms. Matching RASR’s counts in those buckets would yield about 2.36 development WER points if all other errors stayed fixed. This frames the target while full matched training and evaluation determine the actual gain.

## 6. Presentation sequence

1. **Result.** 13.87% versus 15.17% WER on the fixed 75.76-minute package, with 180 fewer errors and a paired interval favoring our checkpoint.
2. **Recipe.** Filtered ATC and simulator speech, separate human-accepted Gold TRAIN, and tightly checked synthetic contrast pairs. The 10% synthetic mix selected better than the 30% mix on development.
3. **Scope.** RASR v1 still leads on the small development set. The 25-minute proposal is separate. The clean English check is informational.
4. **Extra gains.** The expanded GPU-generated pool and the synthetic-only reranker missed the development gate. The separate hosted pool cleared strict admission and the matched comparison launched. The target remains at least three additional WER points on the frozen core.
5. **Release.** The verified aggregate study can be shared through this repository. The evaluation package has its own approved internal-use license. The checkpoint needs a separate release decision tied to its data lineage and hash.

## References

ATCO2 Project Data, ELRA catalogue (http://catalog.elra.info), ISLRN: 589-403-577-685-7, ELRA ID: ELRA-S0484.
