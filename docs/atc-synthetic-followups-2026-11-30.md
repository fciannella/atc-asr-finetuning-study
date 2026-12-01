# Synthetic follow-ups and English diagnostic — 2026-11-30

**The completed follow-ups have not established an additional gain over the incumbent.** Stronger radio effects and new Qwen voices were tested; none met the predefined replication rule. The [confirmed 75-minute result](atc-final-confirmation-2026-11-30.md) remains unchanged: our incumbent scored 13.8690% WER versus RASR’s 15.1686%.

## Completed development comparisons

These results use the separate fixed development set: 100 clips, 1,104 words and 75 source recordings. Lower is better. Each arm selected its lowest beam-4 error count, breaking ties by the earlier checkpoint. The first two studies evaluated steps 1,000/2,000/3,000/4,000; the gentler and full-pool Qwen studies evaluated 250/500/1,000/2,000. All arms started independently from the incumbent.

| Experiment | Arm | Selected step | Errors / 1,104 | Development WER | English WER |
| --- | --- | ---: | ---: | ---: | ---: |
| Incumbent | — | — | **141** | **12.7717%** | **4.7259%** |
| Matched 326-text subset | control | 4,000 | 145 | 13.1341% | 4.9905% |
| Matched 326-text subset | voice | 1,000 | 146 | 13.2246% | 4.7259% |
| Matched 326-text subset | radio | 1,000 | 144 | 13.0435% | 4.8015% |
| Full 2,962-text pool | control | 1,000 | 145 | 13.1341% | 4.9905% |
| Full 2,962-text pool | radio | 1,000 | 143 | 12.9529% | 4.9149% |
| Gentler full-pool adaptation | control | 1,000 | 140 | 12.6812% | 4.6881% |
| Gentler full-pool adaptation | radio | 1,000 | 144 | 13.0435% | 4.7259% |
| Full-pool Qwen substitution | fresh control | 1,000 | 140 | 12.6812% | 4.7259% |
| Full-pool Qwen substitution | voice | 1,000 | 144 | 13.0435% | 4.6881% |

RASR remains better on this development set at 110/1,104 errors (9.9638%). That does not change the opposite ranking on the separate 75-minute benchmark. The two evaluation sets must not be conflated.

### Matched voice/radio experiment

We generated 600 additional Qwen utterances using six fictional voice profiles, including accent-targeted profiles. Automated dual-recognizer and pair checks retained 326 shared texts, yielding 652 clean/noisy rows per arm. Control used original Magpie audio, voice used Qwen audio, and radio used original clean audio with stronger radio effects. Every arm had the same text set and source weights. Automated admission does not establish accent authenticity or replace human review. These additional Qwen utterances are outside the winning model’s training lineage and do not change its published synthetic totals.

This experiment retained only 11.01% of the incumbent’s 2,962 synthetic texts and four of six families. The matched comparison is valid within that subset, but the result does not establish that voice diversity generally cannot help. Narrowing the pool is a possible limitation, not a demonstrated cause of regression.

### Full-pool radio experiment

The follow-up retained all 2,962 admitted texts, all six families and 5,924 clean/noisy rows per arm. It reused original labels and clean audio; only the noisy variant differed between control and radio. No new TTS was generated. All 326 earlier radio waveforms were reproduced exactly. An independent audit checked 8,886 distinct source/transformed waveforms, and preparation rechecked configured source hashes.

The first two completed studies used 63% filtered real / 27% Gold TRAIN / 10% synthetic, no English replay, seed 42, fresh AdamW, peak LR 1e-5 and 4,000 updates on eight A100 GPUs in FP32 with global batch 16. Decoder, normalization and runtime were unchanged. Smoke/resume weights were discarded.

Full-pool radio produced two fewer development errors than control, but two more than the incumbent. The descriptive recording-bootstrap 95% interval for radio minus incumbent is **−0.5758 to +1.0135 percentage points**; versus control it is **−0.9251 to +0.3802 points**. Neither comparison establishes a gain. Both full-pool arms selected step 1,000, their earliest evaluated checkpoint.

### Gentler full-pool adaptation

The gentler study reused the same audited full-pool audio, with peak LR 2e-6, minimum LR 2e-7, warmup 40 and 2,000 updates. All eight jobs completed successfully; independent verification covered both arms, all 16 development decoding cells, the selected English diagnostics and actual exported model hashes.

Control produced 140 errors and radio 144, versus incumbent 141. The control difference is only one error (0.0906 percentage points); its descriptive recording-bootstrap interval versus incumbent is **−0.7505 to +0.5464 points**. Radio was worse than both control and incumbent. No treatment qualified for second-seed replication. The control-only difference is exploratory, not an established synthetic-data gain, and no model was promoted.

## English check of the incumbent

On the fixed 128-clip LibriSpeech test-clean subset (2,645 words, 16.1455 minutes), the incumbent and RASR used matching inference and normalization. Beam 4 was fixed before the check; greedy was diagnostic.

| Model | Beam-4 errors / 2,645 | Beam-4 WER | Greedy errors / 2,645 | Greedy WER |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 125 | **4.7259%** | 132 | 4.9905% |
| RASR | 360 | 13.6106% | 383 | 14.4802% |

This is a small clean read-speech diagnostic, not a comprehensive English benchmark. English was informational and did not reselect the ATC winner. The final ATC stage had no English replay; earlier stages did.

## Completed full-pool Qwen experiment

The full-pool experiment generated all 2,544 planned new Qwen candidates and reused 418 individually passing candidates. Unchanged audio-only dual-recognizer and complete-pair admission retained **1,802 Qwen utterances (901 pairs)**. The other 1,160 texts retain their original Magpie recordings. Both arms preserve all **2,962 texts / 1,481 pairs / six families / 5,924 clean-noisy rows**. All prespecified total, family and voice-profile coverage gates passed.

An independent audit checked **14,816 distinct waveforms**, followed by a post-completion metadata/provenance audit. The voice arm contains 3,604 Qwen rows and 2,320 original-audio fallback rows, totaling 7.108211 variant-inclusive hours; control contains the original 5,924 rows, totaling 7.080875 hours. The Qwen profiles are fictional and accent-targeted. Automated admission does not establish accent authenticity or human transcript acceptance.

Fresh matched control and voice runs used the gentler recipe above. Actual saved training configurations matched except for the synthetic manifests, and all 16 fresh rank starts were verified. Both selected step 1,000. **Voice scored 144 development errors versus control 140 and incumbent 141**, so it failed the frozen replication rule. It improved one clip and worsened five relative to control. The descriptive recording-bootstrap interval for voice minus control is **0.0000 to +0.8272 percentage points**; versus incumbent it is **−0.4274 to +0.9813 points**. No Qwen improvement was established.

English was informational: voice 124/2,645 errors (4.6881%) versus fresh control 125/2,645 (4.7259%). It did not affect selection. All training/evaluation jobs completed successfully, and independent checks verified all 16 development cells, both selected English diagnostics and actual model hashes. A missing preexisting error-summary helper was restored byte-identically to complete diagnosis; training, decoding and scoring were unchanged.

No replication was launched, no model was promoted, and the 75-minute benchmark was not rerun. The approximately 25-minute extension remains excluded. Any further intervention requires a separately frozen experiment; this negative result does not justify relaxing admission or treating the generated data as a demonstrated gain.

## Active follow-up: broader ATC text coverage

A separate experiment has launched after the four negative acoustic follow-ups. Its frozen text inventory contains **12,000 distinct new candidates / 6,000 contrast pairs**, with 2,000 utterances per family and twelve phrase contexts per family instead of four. It adds controller/readback wording, frequency changes, altitude/pressure, speed/heading, taxi/runway instructions and approach reports. Fictional numbers and Gold TRAIN carrier/phonetic vocabulary are used; evaluation references and hypotheses are excluded from generation. A full independent mechanical exclusion and coverage audit passed. This is deterministic Data Designer generation, with no LLM-generated text or expert phraseology approval.

The **24-utterance audio smoke test passed an independent audit of 72 source/clean/radio waveforms**. The bounded supervisor is continuing the 12,000-candidate generation with the same four stock Magpie voices and mild radio processing. Generation will take several hours. These are candidate counts; admitted utterance counts, durations and WER are not yet available. The first text export had repeated indices because of default batching; the guard rejected it before any audio request. Explicit full-inventory batching corrected the export, and all 12,000 distinct rows were rechecked.

The planned treatment retains all 2,962 original admitted texts and adds new admitted texts, sampled uniformly inside the unchanged 10% synthetic source. Both arms retain 63% real ATC and 27% Gold TRAIN. This tests broader text coverage and changes how often individual old synthetic examples are sampled; it does not increase total synthetic source weight. The matched recipe remains 2,000 updates at peak LR 2e-6 from the incumbent. Training has not been submitted. Unchanged dual-recognizer and complete-pair admission, at least 3,000 new utterances, per-family/per-voice coverage gates, and full waveform auditing are required first.

No extra WER gain is claimed. Any qualifying treatment still needs fixed-endpoint second-seed replication before a frozen 75-minute confirmation. The incumbent and extra-25-minute exclusion remain unchanged.

## Synthetic text for decoding

This separate comparison held the incumbent acoustic weights fixed. The 4-gram control used 7,189 distinct real and Gold TRAIN sentences. The treatment added 12,000 audited synthetic sentences, contributing 177,138 of 264,064 words. The two corpora used the same tokenizer and normalization. All LM artifacts and decoding commands were verified.

On development, the synthetic LM at alpha 0.20 scored 139/1,104 errors. Beam 4 scored 141, no-LM MALSD 143, and the best real-and-Gold LM 142. The alpha-zero synthetic run exactly reproduced the no-LM MALSD transcripts. The two-error development difference versus beam 4 had a descriptive paired 95% interval of −1.00 to +0.56 percentage points. The small English diagnostic worsened from 125 to 173 errors on 2,645 words, or 4.73% to 6.54% WER.

The selected alpha and LM were frozen before the 75-minute comparison. The four cells use the same incumbent weights and fixed ATCO2 core, with the extra approximately 25 minutes excluded.

| Condition | Word errors / 13,851 | WER |
| --- | ---: | ---: |
| Incumbent beam 4 | 1,921 | 13.87% |
| MALSD without an LM | 1,920 | 13.86% |
| Real + Gold LM, alpha 0.20 | 2,018 | 14.57% |
| Real + Gold + synthetic LM, alpha 0.20 | 2,009 | 14.50% |

The synthetic LM made 88 more errors than beam 4, a regression of **0.64 percentage points** with a paired 95% recording-bootstrap interval of **+0.31 to +0.96 points**. It made nine fewer errors than the real-and-Gold LM at matched alpha, with an interval of **−0.23 to +0.10 points**. The selected synthetic LM did not provide an additional WER gain on the core. All four scores, prediction alignment and model identities were independently verified. The separate acoustic training campaign is still generating audio.

## Evidence and limitations

The [aggregate evidence snapshot](../reports/atc-synthetic-followups-2026-11-30.json) records every development checkpoint score, model and prediction hashes, verification-receipt hashes, bootstrap comparisons and English scores. Completed study artifacts were independently aligned and rescored, and actual exported model hashes were verified.

These are repeated exploratory comparisons on previously inspected development data. Selecting the best checkpoint and inspecting multiple experiments limits interpretation of small differences and their intervals. No follow-up model was promoted, and none of the completed studies reran the 75-minute benchmark. The existing benchmark result also retains its documented overlap/ancestry limitations.

ATCO2 Project Data, ELRA catalogue (http://catalog.elra.info), ISLRN: 589-403-577-685-7, ELRA ID: ELRA-S0484.

This report distributes aggregate results only; it does not distribute dataset or model artifacts or grant rights to them.
