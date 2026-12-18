# How Parakeet broke the 15% WER wall

*December 16, 2026 experiment · P4-derived Parakeet · ATCO2 Gold*

We were seven word errors away. On a test set of 13,851 reference words, getting below 15% word error rate (WER) meant making at most 2,077 errors. Our best system for individual transmissions made 2,084.

Then we let Parakeet use a clue that pilots and controllers give each other throughout a conversation. **When a pilot reads an instruction back, the same words may be easier to hear the second time.** We used those repetitions to choose among transcripts Parakeet had already proposed. With the same audio, checkpoint and candidate lists, errors fell by 84 to **2,000, or 14.44% WER**.

This result applies to **offline transcription**. The system can use a later transmission to resolve an earlier one. When each clip has to stand alone, our result remains **15.05%**.

## What a readback can resolve

Consider this invented exchange. The example illustrates the decision without quoting benchmark audio.

| What the recognizer has available | Transcript |
| --- | --- |
| First choice for the controller | “descend flight level two **four** zero” |
| Another candidate for the same audio | “descend flight level two **five** zero” |
| Pilot’s initial transcript later in the recording | “flight level two **five** zero” |

The pilot’s transmission supports the phrase “two five zero.” If that evidence outweighs the original ranking, the offline pass selects the second candidate. If Parakeet never proposed that candidate, the pass cannot produce it. A different aircraft could also be discussing another flight level on the same frequency, so repetition can mislead the system.

## How we got within seven errors

We started from P4, which inherited training on roughly 315 hours of machine-transcribed ATCO2 Silver alongside general English speech. For this branch, we continued with human-approved Gold and project-generated speech. An [earlier research system reached 13.87%](atc-final-confirmation-2026-11-30.md) using a broader mix of real and simulator recordings. The question here was whether we could cross 15% under the narrower training scope.

| Milestone on the same Gold benchmark | WER |
| --- | ---: |
| P4 continuation with 80% Gold and 20% synthetic sampling | 17.66% |
| Synthetic examples targeting omitted words, plus transcript reranking | 15.57% |
| Lower learning rate, then 48 synthetic pairs targeting phonetic confusions | 15.33% |
| Updated decoding on the same phonetic checkpoint | 15.31% |
| Fixed blend of Gold, targeted, simulator-style and radio-style examples | 15.07% |
| Vocabulary refinement and per-clip phrase selection | 15.05% |
| **Same candidates with offline recording context** | **14.44%** |

For the 15.07% run, 45% of training draws came from Gold and 55% from synthetic speech. We then used aggregate ATCOSIM phrase frequencies and training vocabulary to write original prompts, rendered them with four voices, and checked clean and radio versions with Whisper and Canary. The new vocabulary pool contained 687 accepted clips. We froze the acoustic encoder and trained the prediction and joint networks for 100 steps, sampling 194 distinct new clips.

That refinement and a phrase scorer together saved three errors. A scorer trained on Gold text alone tied the mixed scorer on development data, so we cannot assign those three errors to synthetic speech alone. The next experiment isolated a different question. **How often could the rest of the recording help us pick a better candidate?**

## How the offline pass works

1. **Keep the first pass fixed.** Save each clip’s selected transcript and ranked alternatives. Group clips by source recording. The rule receives no airport, timestamp, speaker identity or reference text.
2. **Look for repetitions.** Compare each alternative with the original choice. Give credit for newly matched one-, two- and three-word sequences in other clips’ first-pass transcripts. Subtract credit for matches the change would lose. Longer phrases carry more weight and common words carry less.
3. **Limit changes.** Consider only candidates within two word edits of the first choice. A change to spoken digits requires a newly supported phrase of at least two words containing a digit. Keep the original unless the evidence clears a threshold that accounts for candidate rank and edit count.
4. **Decide once.** Every decision uses the original first-pass transcripts. An edit cannot propagate through the recording and reinforce itself.

We selected the rule on 159 calibration clips (208 → 202 errors), then checked it on 100 reviewed development clips (150 → 145). We froze the rule before scoring the 75.76-minute Gold benchmark. Shuffling input order and replacing recording names with opaque labels reproduced all 1,269 outputs. Giving each clip its own recording ID produced zero changes.

## Where the 84 errors went

| System | Substitutions | Deletions | Insertions | Total errors | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parakeet per clip | 1,379 | 440 | 265 | 2,084 | 15.05% |
| Parakeet with offline context | 1,300 | 421 | 279 | 2,000 | **14.44%** |
| RASR beam 16, per clip | 1,369 | 449 | 262 | 2,080 | 15.02% |

The pass corrected a net 79 substitutions and 19 deletions at the cost of 14 extra insertions. Of 160 changed clips, 103 improved, 34 worsened and 23 had the same error count.

| Recording type | Clips | Reference words | Per-clip errors | Offline errors | Errors saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multiple clips | 906 | 9,260 | 1,467 | 1,383 | 84 |
| Single clip | 363 | 4,591 | 617 | 617 | 0 |

The gains were concentrated. Sydney accounted for 68 of the 84 errors saved. Across all airports, transmissions of 7–14 words accounted for 53. Those groups overlap. On transmissions of 15 words or more, offline Parakeet still made 25 more errors than RASR.

**Numbers deserve separate review.** On the 61 clips where the sequence of spoken digits changed, digit-only errors fell from 74 to 33. Thirteen clips got worse on that measure. A lower overall WER cannot establish that callsigns, altitudes or clearances are correct.

## What we can claim

The offline pass reduced WER by **0.61 percentage points** versus the same Parakeet system running per clip. A paired bootstrap with 20,000 draws over 768 whole recordings gave a 95% interval of **−0.82 to −0.41 points** for offline minus per-clip WER.

The observed lead over RASR was **0.58 points**. RASR had no access to the extra recording context, and the 95% interval for the difference included zero (−1.25 to +0.09 points). The result clears our numerical target on this benchmark. A reliable head-to-head claim needs matched context and fresh recordings.

We have used this benchmark repeatedly, and 528 clips appeared in an earlier P3 validation split. The next test should use unseen recordings and compare three conditions on the same audio — isolated clips, earlier transmissions only, and the full recording. That would tell us how much of the gain survives when a transcript must be delivered before the pilot replies.

### Related reports

- [Training history, sampling weights and synthetic speech design](parakeet-atc-finetuning-report-2026-12-10.md)
- [Geographic coverage and airport-level WER](parakeet-atc-geography-2026-12-18.md)
- [Evaluation history and overlap audit](evaluation-tracker.md)
