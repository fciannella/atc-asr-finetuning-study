# Parakeet ATC Fine-Tuning

*Experiment history and dataset design, December 10, 2026*

## Where the model stands

The best verified Parakeet checkpoint under the current adaptation scope scored **15.07%** word error rate (WER) on the locked Gold benchmark. It made 2,087 errors to RASR’s 2,080. The flat Gold-and-synthetic blend saved 33 errors from the prior Parakeet configuration. Eight fewer errors would put it ahead of RASR.

| Configuration on the locked Gold core | Word errors | WER |
| --- | ---: | ---: |
| **Parakeet, current flat-blend checkpoint** | **2,087** | **15.07%** |
| RASR Parakeet v1, native beam 16 | 2,080 | 15.02% |
| Parakeet, previous Gold + synthetic configuration | 2,120 | 15.31% |
| Parakeet, historical research specialist, native beam 4 | 1,921 | 13.87% |
| RASR Parakeet v1, native beam 4 | 2,101 | 15.17% |

## How we got here

The historical specialist used real ATC and simulator speech before a targeted synthetic refinement. Its final mix was 63% filtered ATCOSIM and ATCO2 real or simulator speech, 27% Gold TRAIN, and 10% newly generated synthetic speech. The final stage drew from 8,401 real or simulator rows, 798 Gold clips, and 5,924 synthetic waveform rows. The selected step 3,000 beat RASR by 180 errors at matched beam 4. That research mix included sources beyond the current adaptation scope. [November 30 matched evaluation](atc-final-confirmation-2026-11-30.md).

The current branch started from the archived P4 checkpoint and inherits its licensed Silver lineage. New adaptation used approved Gold and project-generated speech. An 80% Gold / 20% synthetic continuation reached 17.66%. Replacing 394 synthetic contrast pairs with omission-focused pairs reached 15.57% with reranking. A lower learning rate reached 15.35%, and a 48-pair phonetic replacement reached 15.33%. Decoder changes on those phonetic weights brought the score to 15.31%. [Earlier checkpoint and decoder history](atc-rasr-transcribe-briefing-2026-12-10.md#what-transferred-to-the-gold-and-synthetic-branch).

## What the benchmark measures

Locked Gold has 1,269 clips, 13,851 reference words, and 75.76 minutes from 768 recordings. The paired 95% interval for current Parakeet minus RASR is −0.61 to +0.71 WER points. The historical P3/P4 audit identified 528 core clips used in earlier validation. Those clips make the locked core a fixed regression set. A recording-disjoint test would give stronger evidence of generalization. [Benchmark and exposure audit](atc-rasr-transcribe-briefing-2026-12-10.md#results-on-the-fixed-atco2-core).

## The data blend behind 15.07%

The winning flat mix used the same sampler weights in both phases. The percentages describe expected training draws. The counts and hours describe the available manifest rows and include alternate waveform renditions.

| Source | Training rows | Row-hours | Draw weight |
| --- | ---: | ---: | ---: |
| Human-accepted Gold TRAIN | 639 | 0.74 | 45.0% |
| Established clean/radio synthetic pool | 5,924 | 7.13 | 20.0% |
| Qwen simulator-style synthetic | 5,758 | 8.70 | 31.5% |
| Qwen radio-style synthetic | 431 | 0.67 | 3.5% |
| **Total** | **12,752** | **17.25** | **100.0%** |

## Fine-tuning hours and composition versus RASR v1

The closest comparison is our **15.07%** checkpoint under the current adaptation scope and **RASR Parakeet v1 at 15.02%** on the same locked Gold core. The table compares their documented fine-tuning pools. Our hours cover the flat phase A and phase B source manifests counted once. The checkpoint also inherits earlier P4 training. RASR hours are reconstructed from the published sources and recipe.

| Data component | Our 15.07% Parakeet | RASR Parakeet v1 |
| --- | --- | --- |
| Human-accepted Gold | **0.74 h**, 639 clips, sampled at **45%** | No equivalent separate Gold pool reported |
| Public ATCO2 and ATCOSIM | Outside the current flat continuation | **About 10.09 h** across the two published train splits before recipe filtering. The recipe repeats each source **10×** |
| Synthetic speech | **16.51 h**, 12,113 waveform rows. **7.13 h** established clean/radio, **8.70 h** Qwen simulator-style, and **0.67 h** Qwen radio-style. Together they account for **55%** of draws | **About 388 h** of noisy Tada-synthesized RadioTalk after the recipe’s 18-second filter, reconstructed from a **200,000-row** cap. RadioTalk has a **1×** multiplier |
| Explicit English replay | None in the flat continuation | None reported in the v1 recipe |
| Documented continuation scope | **17.25 h** of waveform rows across all four sources | About 388 h of synthetic waveform audio plus the public ATC and simulator anchor |

The RadioTalk reconstruction measures **396.77 h before duration filtering** across the first 200,000 rows of the pinned public snapshot. The **about 388 h** estimate applies the published duration rule using a sample of WAV headers. RASR’s exact consumed-example manifest and optimizer draws are unavailable. Both synthetic hour figures count channel renditions, so RASR’s reconstructed synthetic pool is **about 24×** ours on a waveform-duration basis. The sampler percentages above describe our training draws, while RASR’s multipliers repeat manifest rows. [RASR v1 model card](https://huggingface.co/twangodev/rasr-parakeet-v1/blob/1faf953af2f07946566ff426e4609d0325f61b33/README.md) · [Pinned RASR recipe](https://github.com/twangodev/rasr/blob/ddff2ba501ab78f2820d159325ca3ff26699a94e/configs/train/rtx6kpro/v1-mixed.yaml) · [Duration reconstruction](atc-asr-project-report.md#fine-tuning-audio-hours)

Our historical **13.87%** specialist had a different final mix. It sampled **63%** filtered real/simulator ATC (**9.76 h**), **27%** Gold TRAIN (**0.91 h**), and **10%** project synthetic (**3.54 h** of original utterances or **7.08 h** with clean/radio renditions). That is **17.75 h** of final-stage waveform rows. Its earlier synthetic pilot brought the synthetic lineage total to **3.94 h** of source utterances or **7.88 h** with both renditions. Earlier stages also had English replay available. The historical score came from a different data scope and was compared with RASR at matched beam 4. [Historical training inventory](atc-final-confirmation-2026-11-30.md#training-datasets-rasr-v1-versus-our-winning-checkpoint)

## Why the flat blend advanced

Both curricula started from the 15.33% phonetic weights. Each ran two 2,000-update phases on eight A100s with a global batch of 16. Peak learning rates were 3 × 10⁻⁶ in phase A and 1.25 × 10⁻⁶ in phase B. The flat arm kept the blend above. The synthetic-first arm used 10% Gold, 20% established synthetic, 63% simulator-style, and 7% radio-style in phase A, then 80% Gold and 20% established synthetic in phase B. The two curricula had equal expected source draws after all 4,000 updates.

| Reviewed development errors | Step 250 | Step 500 | Step 1,000 | Step 2,000 |
| --- | ---: | ---: | ---: | ---: |
| **Flat mix, phase B** | **157** | **151** | **159** | **157** |
| Synthetic-first mix, phase B | 169 | 166 | 164 | 160 |

Step 500 of flat phase B had the fewest development errors, at 151 of 1,104 words across 100 reviewed clips. The selection beat the 155-error incumbent without changing the frozen decoder. Locked Gold used beam-16 hypotheses, an approved Gold-trained trigram and selective name correction, and a fixed acoustic rule that can remove a likely inserted word. An independent job recounted the 2,087 errors.

## What happened to the extra Gold

The Gold intake audit identified 159 additional accepted clips, or 10.19 minutes from 106 recordings, bringing the candidate Gold TRAIN pool to 798. The matched 80/20 test with those extra clips scored 158 development errors. The original-size control scored 157, and the then-incumbent scored 155. The 15.07% run therefore used the original 639 Gold clips. [Matched Gold expansion](atc-rasr-transcribe-briefing-2026-12-10.md#additional-gold-training-crops).

## How we created the synthetic data

### Targeted contrast pairs

The original text generator combined generic ATC phrase templates, vocabulary from approved Gold training, and fictional identifiers and values. The six families covered carrier names, single-digit callsign changes, spoken number formats, phonetic identifiers, approach-report phrasing, and short clearances. The pair structure isolated the pronunciation or word sequence we wanted the model to learn.

> An illustrative pair would be “Cedar Two Four Seven, turn left heading two seven zero” and “Cedar Two Four Seven, turn left heading two eight zero.” The same context and voice make the changed number the meaningful distinction.

The 6,000-utterance expansion used four stock Magpie voices. It kept a clean rendition and generated a radio rendition with a 300–3,400 Hz bandpass and Gaussian noise at 20, 25, or 30 dB signal-to-noise ratio. Whisper and Canary checked the intended contrasts, and waveform checks verified the audio. Both members of a contrast pair had to pass. The 2,962 accepted utterances yielded 5,924 waveform rows. Later omission and phonetic batches replaced selected pairs while holding the pool size fixed. [Historical synthetic inventory and methods](atc-final-confirmation-2026-11-30.md#total-synthetic-data-in-the-winning-lineage).

### Fictional simulator and radio scenes

The scale-up used original controller instructions and pilot readbacks written as deterministic templates. Simulator scenes covered patterns such as heading, altitude, route, and frequency changes. Radio scenes added tower and ground contexts such as taxi, runway crossings, approaches, and go-arounds. ATCOSIM and ATCO2 recordings and transcripts were excluded from prompt authoring and synthesis. Reference text was used only for overlap rejection.

An offline, pinned Qwen3-TTS model rendered the scenes with six fictional VoiceDesign anchors. The clean simulator treatment varied speaking rate and normalized levels. The radio treatment applied varied bandpass limits and injected newly generated noise at 15, 20, 24, or 28 dB signal-to-noise ratio. Quiet-frame spectral statistics and level distributions from the 639 approved Gold clips shaped the generated noise and levels. The pipeline used aggregate measurements without mixing in recorded speech or noise samples.

Whisper and Canary independently transcribed both the clean and final audio. Admission required exact agreement with the authored label in all four views after normalization. Scripts and hashes bound each waveform to its intended text and channel parameters. Production admitted 7,145 clips. Earlier duration matching within voice and speaker role kept 6,189 for the winning run and left 956 screened examples available for expansion.

## Why we think the synthetic data helped

- **Targeted practice on known errors.** Contrast pairs give the model examples where a small change in the audio changes the correct callsign, number, or word. Reusing the voice and surrounding phrase helps isolate that distinction. In a matched comparison, replacing 48 complete phonetic pairs (96 utterances) within the existing pool reduced reviewed development errors from 162 to 157. The earlier 80% Gold / 20% synthetic continuation made 184 development errors, compared with 186 for Gold-only. [Matched Gold and synthetic experiments](atc-rasr-transcribe-briefing-2026-12-10.md#what-transferred-to-the-gold-and-synthetic-branch).
- **More coverage of ATC speech and radio conditions.** The clean and radio renditions expose the model to the same words under different acoustic conditions. The fictional simulator and radio scenes add voices and controller–pilot exchanges across more operational contexts. Keeping Gold in the blend throughout training may help the model carry that practice over to real speech. With the updated pools and a frozen decoder, the flat blend reached 151 development errors versus 160 for the synthetic-first schedule, despite equal expected source draws over the full schedule. It then reduced locked Gold errors from 2,120 to 2,087 (15.31% to 15.07% WER).

The pair-replacement experiment supports targeting known error patterns. The larger run supports the flat training recipe as a whole. The individual contributions of radio noise, voice variety, and added scene types have yet to be measured separately.

## Follow-ups and current status

Follow-up experiments required an improvement on the 151-error reviewed development score before another locked evaluation.

| Follow-up | Verified observation |
| --- | --- |
| Continue 600 steps on the same blend | Best development result was 155 errors. A separate replay recovered the missing update 250 and also scored 155. |
| One-word acoustic substitutions | Improved from 212 to 209 errors on the calibration set. The frozen rule raised reviewed development errors from 151 to 158. |
| Heavier use of new synthetic speech | The saved synthetic-heavy phase-A checkpoints scored 168 and 166 development errors at steps 1,000 and 2,000. |
| Waveform amplitude compression | 544 of 566 pairs passed transcript screening. The rendered pairs reduced the median peak-to-RMS gap by 3.10 dB. Training kept labels, durations, and source weights fixed. |
| Additional synthetic prompts | Added 915 simulator clips and 41 radio clips, or 83.4 minutes. The pools grew to 6,673 simulator-style and 472 radio-style clips at the same sampler weights. |

## The two newest runs have saved checkpoints

The compression and prompt-expansion runs each completed 600 optimizer updates and saved checkpoints at 100, 250, 400, and 600. A scheduler interruption caused both allocations to time out after the checkpoints were saved and canceled the dependent evaluations. As of December 10, neither run had a verified development score.

The next step is to requeue development evaluation from the saved checkpoints. A result below 151 development errors qualifies for locked Gold. A fallback is ready if neither experiment produces a verified win. It adds the 956 clips starting from the earlier phase-A checkpoint and repeats the 2,000-update phase-B schedule that produced 15.07%.

The current adaptation uses approved Gold and project-generated speech and retains the documented P4 ancestry. The training and generation pipelines excluded protected evaluation audio and references. The overlap check used protected text only to reject matches. The underlying data and model artifacts remain subject to their respective usage terms.

## Benchmark verification

The independent recount used frozen predictions and the same normalized references for both systems. The paired interval resamples source recordings. The project retains the evaluation plan, checkpoint digest, and training and scoring records.
