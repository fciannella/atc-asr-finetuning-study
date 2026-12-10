# ATC speech recognition briefing — December 10, 2026

**Parakeet beat RASR in the historical research comparison.** The specialist scored **13.87% WER versus 15.17%** at the same beam width on the 75-minute benchmark. The current P4-derived branch, whose new adaptation uses Gold and project-generated speech, reached **15.31%** and trails the strongest tested RASR decode (**15.02%**) by **40 word errors**. Nemotron Transcribe improved from **44.90% to 17.50%** on the same benchmark. Replaying the Parakeet specialist's final data mix on Transcribe improved development WER and increased benchmark WER to **17.73%**.

## Results on the fixed ATCO2 core

| Model or decode | Word errors / 13,851 | WER |
| --- | ---: | ---: |
| Historical Parakeet v3 specialist, native beam 4 | 1,921 | **13.87%** |
| RASR Parakeet v1, native beam 4 | 2,101 | 15.17% |
| RASR Parakeet v1, native beam 16 | 2,080 | **15.02%** |
| P4-derived Parakeet, Gold and project synthetic, with the frozen acoustic insertion rule | 2,120 | **15.31%** |
| Nemotron 3.5 Transcribe 30B-A4B, original base | 6,219 | 44.90% |
| Transcribe, selected extended Gold/synthetic continuation | 2,424 | **17.50%** |
| Transcribe, replay of the historical Parakeet final mix | 2,456 | 17.73% |

The beam-4 comparison saved **180 errors**, or **1.30 absolute WER points and 8.57% relative**. A paired bootstrap by source recording puts the 95% interval for the benefit at **0.75 to 1.85 points**. The same specialist scored 13.86% with a no-language-model MALSD decode in a diagnostic. On the P4-derived branch, saving 40 more errors would tie RASR at beam 16 and saving 41 would move ahead. [Matched November confirmation](atc-final-confirmation-2026-11-30.md) · [RASR decoding and ancestry audit](atc-morning-brief-2026-12-08.md)

The core is **1,269 clips from 768 recordings, 75.76 minutes**. The reviewed December development set contains **100 clips and 1,104 words**. The English guard is **128 LibriSpeech test-clean clips and 2,645 words**. Standalone ATC WER uses the same lexical normalization and pooled references. Transcribe uses native NeMo decoding, with output caps counted separately. Development selects checkpoints. The core is a historical, repeatedly used regression benchmark, and the audit traces **528 core clips** to P3/P4-era validation. The remaining 741 have no recording match in the audited manifests. Upstream exposure is unresolved. A separate 234-clip extension is outside the headline comparison. [Benchmark overlap audit](atco2-training-overlap-audit-2026-11-06.md) · [P4 selection exposure](atc-morning-brief-2026-12-08.md)

## What beat RASR on Parakeet

The specialist built up real ATC exposure before the final targeted synthetic stage. The final stage selected update 3,000 from a 4,000-update run. Its source percentages are sampler weights. General-English replay was used in the earlier recovery and pilot stages.

| Stage | Selected updates | Data |
| --- | ---: | --- |
| Real ATC specialist | 45,000 | Filtered real ATC and simulator speech |
| Recovery | 1,250 | 20% real ATC, 30% Gold TRAIN, 50% general English |
| Targeted synthetic pilot | 1,500 | 40% real ATC, 30% Gold, 20% general English, 10% pilot synthetic |
| Final ATC refinement | 3,000 | **63% filtered real/simulator, 27% Gold TRAIN, 10% new synthetic** |

The final real/simulator pool had **8,401 rows and 8,022 distinct waveforms** from ATCOSIM and ATCO2. It used 798 Gold clips and **2,962 of 6,000 generated utterances**, rendered as 5,924 clean and radio waveforms. An earlier pilot contributed 330 synthetic utterances to the preceding stage. The screened pairs concentrated on plausible ATC confusions in controlled contexts, including callsigns, spoken numbers and phonetics. The generation pipeline rendered both clean and band-limited radio audio and applied two recognizers, exact contrast checks and waveform checks before retaining a complete pair. The two stages admitted 3,292 synthetic utterances from 3.94 hours of underlying synthetic speech. [Historical training recipe and corpus accounting](atc-final-confirmation-2026-11-30.md)

Increasing synthetic sampling from 10% to 30% in the specialist experiment moved the development result from **141 to 145 errors**, tying the control at 145. RASR v1 scored 110 errors on that separate development set. Its publisher reports use of ATCO2, ATCOSIM and a 200,000-row noisy RadioTalk subset. The historical win measures the full curriculum on this benchmark, where the models' real and synthetic pools and sampling recipes differed. [Matched controls and RASR data attribution](atc-final-confirmation-2026-11-30.md)

A separate P4 experiment helped identify the value of staging. A direct mixed adaptation scored **18.37%** at beam 4. A version with **5,000 real-only updates followed by 2,000 mixed updates** scored **15.02%** at beam 4, saving **465 errors** against the direct run. Its 21-error advantage over RASR at beam 4 had a paired interval that included a tie. The **13.87%** specialist used the longer curriculum above. The real and simulator sources in those research runs carry separate usage terms. [Parakeet comparison and data provenance](atc-asr-project-report.md)

## What transferred to the Gold and synthetic branch

This branch starts from the archived P4 checkpoint and inherits its Silver lineage. Its new training uses Gold and project-generated speech. The main comparison from that starting point used a fixed 80% Gold / 20% synthetic continuation recipe. Results below use the fixed core and identify decoder changes alongside training changes.

| Change | Core WER | Finding |
| --- | ---: | --- |
| Initial Gold + synthetic refinement | 17.66% | Reached 184 development errors versus 186 for Gold-only and 217 for archived P4 |
| Screened omission-targeted replacement pairs | 16.09% beam 4, 15.57% reranked | Replaced 394 pairs inside a fixed-size pool. The selected continuation reduced development errors to 178 |
| Lower learning rate continuation | 15.35% | Continued from the stronger targeted checkpoint |
| Phonetic contrast replacement | 15.33% | Swapped in 48 complete pairs (96 utterances) and moved matched development errors from 162 to 157 |
| Insertion-targeted replacement | 15.34% | Combining the cohorts and giving the phonetic cohort more sampling weight failed to improve the selected result |
| Selective name reranking, then frozen acoustic one-word insertion removal | **15.32% → 15.31%** | Same phonetic weights. Errors moved from 2,122 to 2,120, with **155/1,104 (14.04%)** on reviewed development |

The branch improved by 2.35 points from the initial Gold-plus-synthetic core run, from 17.66% to 15.31%. The experiments changed training and decoding across that sequence. The **15.33%** checkpoint came from a small, screened **replacement** inside an established pool, and the last two locked errors came from decoding. For a replication, the controls that matter are the starting checkpoint, targeted linguistic contrast, clean/radio pairing, replacement pool size, sample weights and unchanged decoder. [Project experiment report](atc-asr-project-report.md) · [Synthetic protocols and ablations](atc-synthetic-followups-2026-11-30.md)

### Follow-ups that tested the data hypothesis

| Experiment | Observed result |
| --- | --- |
| More generic synthetic context variety in the historical specialist mix | Initial result was 139 development errors versus 143 for control and 141 for the incumbent. Seed 43 reversed the ordering at 145 versus 140 and the comparison ended on development |
| Simulated ATCOSIM/ATCO2-style replacement of the real-heavy portion | New fictional speech used stock voices and an aggregate Gold-training radio profile. The 7,145-clip treatment scored **160/1,104 (14.49%)** versus **175 (15.85%)** for its matched generic control and **155 (14.04%)** for the P4-derived incumbent. A separately requested historical core decode scored **16.42%** |
| Extend the incumbent phonetic recipe with the original Gold and synthetic pools | Seed 46 selected 2,000 updates at **157/1,104 (14.22%)**. A separately requested core decode scored **15.57%**, 36 more errors than the 15.31% incumbent |
| Screen another ad hoc phonetic batch | Generated 160 utterances in 80 pairs and admitted 27 pairs. The selected recognizer showed zero target misses across 58 checked target positions per clean/radio condition, so the pilot provided no target failures to justify scaling |

Replacing the real/simulator portion with generated speech lowered development WER by 1.36 points against the generic synthetic control. The treatment's 16.42% core result leaves the value of that substitution unproven for the winning recipe. The project also tried broader radio and accent variation, recording rebalancing, revoicing, short excerpts, number-focused reweighting and acoustic timing. Those follow-ups did not displace the selected checkpoint. [Synthetic follow-up record](atc-synthetic-followups-2026-11-30.md) · [Project experiments and aggregate error audits](atc-asr-project-report.md)

### Additional Gold training crops

The matched continuation expanded Gold TRAIN from **639 to 798 clips**, adding **10.19 minutes from 106 new recordings**. The intake audited source and crop hashes and found no clip, recording or waveform collision with reviewed development, the historical core or its extension. The run holds the synthetic pool fixed at 2,962 utterances with clean/radio variants, retains the same 80/20 Gold/synthetic sampler, and uses the phonetic checkpoint and frozen decoder. It ran 2,000 updates on eight A100 GPUs at a peak learning rate of 1.25 × 10⁻⁶ and evaluated 250, 500, 1,000 and 2,000 updates. Advancement requires a seed-46 development win over both the same-recipe control and the 155-error incumbent, followed by a fresh matched seed at the chosen treatment endpoint.

| Seed-46 continuation | 250 updates | 500 updates | 1,000 updates | 2,000 updates |
| --- | ---: | ---: | ---: | ---: |
| Original Gold pool, development errors | 161 | 158 | 162 | **157** |
| Expanded Gold pool, development errors | **158** | 160 | 159 | **158** |

**Decision.** The expanded pool tied its best score at steps 250 and 2,000. The earlier endpoint selected by the tie-break scored **158/1,104 (14.31%)**, one error above the best matched control (**157/1,104, 14.22%**) and three above the incumbent (**155/1,104, 14.04%**). At step 250, the expanded pool saved three errors against the control at that same step. The paired 95% recording-bootstrap interval for expanded minus original WER was **−0.78 to +0.28 points**. The prespecified rule ended the experiment at development before replication or a core decode. The **15.31%** core result remains the branch's best.

## Nemotron Transcribe experiments

The offline **Nemotron 3.5 Transcribe 30B-A4B** work is separate from the N4 streaming model. The P4-style curriculum and its later phases used eight GPUs, BF16, rank-32/alpha-64 LoRA and trainable ASR encoder and projection, preserving timestamp parameters and the other frozen branches. December selection used the reviewed development set, zero capped development outputs and an English regression guard. The November pilot used the earlier 1,108-word development references, so its base and candidate should be compared within that row.

| Phase | Development WER | English guard WER | Core WER | Outcome |
| --- | ---: | ---: | ---: | --- |
| November bounded LoRA pilot | 44.49% base → 48.38% best | — | — | 20 h Silver + 5 h English, frozen speech encoder, 500 updates. A strict loader initially rejected new LoRA tensors, and recovery verified the base weights before allowing training. Repetitive runs hit the output cap and the final test was cancelled |
| December base rescore | 43.21% | 1.70% | **44.90%** | Reference point for the reviewed December references and native decoder |
| P4-style Silver/English curriculum | **28.80%** | 2.04% | — | Used the verified Silver step 9,000 parent. The original curriculum planned 20,000 steps. Sampler restore overhead interrupted later chunks, and the November Gold phase was held after the overlap audit |
| Gold + screened Magpie synthetic | **20.47%** | 1.93% | **18.93%** | Selected step 500 from the 50/50 mix, using 1,032 Gold clips and 15,080 synthetic waveforms |
| Continue the same original mixture | 20.83% at 750, 20.65% at 1,000 | 1.89%, 2.08% | — | These continuation checkpoints did not beat step 500. The original remains the parent for the next recipe |
| Add 550 targeted synthetic clips | **20.29%** | 1.93% | **18.74%** | The first attempt stopped before an update due to a batch-accounting callback. Its training-side diagnostic was 17.20% on 100 clips. The repaired 50/40/10 Gold/background/targeted run selected its earliest tied endpoint at 100 |
| Extend to 1,500 updates, matched pool expansion | **17.48%** existing vs 17.57% expanded | 1.97% existing | **17.50%** existing | Control with the existing pools beat the arm with 4,354 additional synthetic clips. The development winner scored 2,424 errors on the core |
| ATCOSIM-style radio ablation | 17.57% baseline radio vs 17.84% Gold-profiled radio | 1.93% for both | — | Compared the same 299 utterances, 34.37 minutes, with different radio rendering. Both arms trailed the incumbent's 193 development errors |
| Replay the historical 13.87% Parakeet final mix | **15.76%** | 2.19% | **17.73%** | From the Transcribe incumbent, 1,500 steps at 63% real/simulator / 27% Gold / 10% synthetic. Development improved by 19 errors and the core worsened by 32 |

The initial 500-step Gold and synthetic run eliminated **3,597 word errors** against the same December base on the core. The repaired targeted phase reached every Gold and targeted clip in its pools after 500 updates, but saw **44.46%** of the background synthetic waveforms. At 1,500 updates the control was still improving and finished ahead of the expanded pool. That comparison supports giving the established mix more time. It leaves the value of the added clips unproven at this budget. The December experiments with **1,032 Gold clips** included the separate extension in their training pool, so only the reviewed development and 75-minute core serve as evaluation for those runs. The historical-mix replay takes **798 Gold clips** in its final stage and inherits its Transcribe parent. [Initial pilot](nemotron-transcribe-atc-pilot-2026-11-06.md) · [Silver curriculum and recovery](nemotron-transcribe-p4-curriculum-2026-11-07.md) · [Gold reclaim audit](gold-training-reclaim-audit-2026-11-16.md)

The historical-mix replay used the same final-stage pools as the Parakeet run, including 8,401 real/simulator rows, 798 Gold clips and 5,924 synthetic variants. Its Transcribe development WER improved at each checked endpoint (16.67%, 16.21%, 15.76%). On the core it made **74 more substitutions, 12 fewer deletions, and 30 fewer insertions**. Each Transcribe core decode in that head-to-head had one token-limit hit. The **17.50% incumbent** is 27.40 points below the original base and **2.48 points above** RASR at beam 16. The replay's final English guard count was 58 errors versus 52 for the incumbent.

## Next decision

Keep the **15.31% Parakeet** and **17.50% Transcribe** configurations as the comparison points until a challenger earns a core win. For Parakeet, use training-side error analysis to choose a narrow change and check it against matched controls on new recording-disjoint development. The earlier exposure audit found 35 excess insertions versus RASR on the 741-clip group for the 15.32% predecessor, which gives an error category to target. Report substitutions, deletions and insertions separately and avoid using those historical core examples to tune the change. [Insertion and exposure audit](atc-morning-brief-2026-12-08.md)

For Transcribe, diagnose the substitution increase on training-side diagnostics or a fresh recording-disjoint development set before repeating the historical mix. A new recording-disjoint evaluation set is the next step for a stronger generalization claim across both models.
