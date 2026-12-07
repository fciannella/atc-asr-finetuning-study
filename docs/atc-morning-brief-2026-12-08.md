# ATC ASR morning brief

December 8, 2026

Our P4-derived checkpoint scores **15.32% WER** on the fixed 75-minute ATC benchmark. RASR Parakeet v1 scores **15.02%**. We are 42 word errors behind and would need to save 43 to move ahead. The paired 95% interval for our WER minus RASR spans **−0.35 to +0.96 percentage points**. The numerical standings are clear, and the interval includes a tie.

The current adaptation starts from P4's licensed Silver lineage and uses approved Gold and project-generated synthetic speech. The earlier 13.87% WER research result used additional real ATC and simulator speech outside this adaptation scope.

## What the new audit found

We independently replayed the existing predictions on OCI job `39638207` and reproduced the published counts. We grouped the results by historical P4 selection exposure before looking at the differences.

| Benchmark group | Clips | Reference words | Ours | RASR v1 | Extra errors for ours |
| --- | ---: | ---: | ---: | ---: | ---: |
| All clips | 1,269 | 13,851 | 2,122 · 15.32% | 2,080 · 15.02% | 42 |
| No recording match in audited P3/P4 manifests | 741 | 8,222 | 1,294 · 15.74% | 1,259 · 15.31% | 35 |
| Previously used in P3 validation | 528 | 5,629 | 828 · 14.71% | 821 · 14.59% | 7 |

On the 741-clip group, our model made **185 insertions** versus **150 for RASR**. We also made 17 more substitutions and 17 fewer deletions, which cancel in net word errors. The 95% interval for the total WER gap on this group spans −0.35 to +1.20 percentage points. The ancestry audit covers the available P3 validation and P4 Gold training manifests. The 741-clip group has no recording match in those manifests. The other 528 clips were used during P3 validation, and the separate 25-minute extension is outside this benchmark.

The latest synthetic pilots found no repeatable new target-word failure from faster delivery or competing speech under both recognizers' local agreement checks. The earlier 257-pair competing-speech continuation tied its matched-noise control at 159 development errors. The incumbent scored 156.

## Recommended next experiment

Test **one narrowly scoped insertion-suppression rule** with the current checkpoint and decoder as the control. Calibrate on approved Gold training recordings, then freeze the rule before scoring reviewed development. Use acoustic support to limit it to short insertions where removing the span is supported by an existing hypothesis. A prior insertion-risk rule added deletions, so count substitutions, deletions and insertions separately and report the 83 development clips with no recording match in the audited P3/P4 manifests.

Advance to the locked benchmark only if the frozen rule beats 156 errors on the 100-clip development set, avoids a regression on the 83-clip group and does not add deletions overall. The locked audit is descriptive and does not supply training prompts, thresholds or candidate selection examples. This result is ready for the morning even if the follow-up experiment needs more time.
