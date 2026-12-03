# Evidence notes for the circulation draft

These notes retain the numerical and protocol details behind the narrative. They are not part of the compiled manuscript. The trajectory and replication values come from the December 1 experiment reports. The OLMo location comparison below also uses the original paired item predictions.

## S4 — comparison with existing evaluation

- Original BABILong QA1/QA2: 128 fixed examples per task, published 0k prompts, two demonstrations, greedy generation, pinned harness substring scoring. Harness commit: `ccfa4ad1cdd3580d78c49967817115fb14144b50`.
- Matched static possession-and-location worlds are a separate distribution, with paired natural-language and symbolic renderings. The direct comparison of accuracy, coding length and probability decomposition is **within the matched task**, not a numerical comparison of performance between the two distributions.
- With both links supplied, the four possible location continuations were each one native token, including the leading space after the final word of the prompt. For OLMo 2–1B from 4k to 16k, the mean reduction in correct-answer cost was 0.850 bits [0.331, 1.393]. Validity accounted for 0.843 [0.443, 1.237] and discrimination for 0.008 [−0.264, 0.292]. Component means add before rounding. The 1.80 probability ratio is a ratio of geometric means over these same questions.
- At 32k, QA1/QA2 accuracy: Pythia-1B 50.8%/39.8%; OLMo 2–1B 51.6%/35.9%. Matched both-link gain (natural/symbolic): Pythia +0.085/−0.141 bits; OLMo +0.032/−0.184 bits. Neither model qualified the two-link probe in either rendering. Direct lookup passed in both Pythia renderings and OLMo's natural-language rendering.
- If L_ab denotes loss when link A and link B are supplied according to binary a,b, then `J_AB = L_10 + L_01 − L_00 − L_11` measures nonadditivity of coding benefits. In a four-location idealized world with independent uniform permutation assignments and no leakage, the oracle's costs in the 00,10,01,11 conditions are 2,2,2,0 bits and J_AB=2 bits. The empirical OLMo symbolic interaction at 32k was +0.133 bits [0.020, 0.259], despite raw loss increasing when both links were supplied and no directional rewire passing (0/4). Interaction alone is insufficient to establish faithful composition.
- Measurement expense: 2,112 forward passes, 1.39 million processed input tokens, approximately seven minutes synchronized VM measurement.

### Paired OLMo location answers

The descriptive checkpoint comparison uses all 12 worlds, four queries per world and two orderings per query (96 pairs). The four checkpoint statistics are in the manuscript. Correct among valid uses only the examples where the full-vocabulary top token was a permitted location. Restricted accuracy ranks the four location tokens on every example. For the intervals, we differenced the two checkpoints within each item, averaged the eight differences within each world, and took percentile limits over 4,000 paired whole-world resamples using the protocol seed `(20261201, 244)`.

For the output-transition comparison we adapted Long et al., §3.2, to a change of checkpoint while keeping the prompts fixed. Each top token in these cells decoded to a leading space and one lowercase English word. The four label words were bedroom, garden, kitchen and office. No outside token contained an alternative formatting of one of those words. This one-token task has no observed in-space/out-of-format cases. Longer generated answers would require their own format rule. [Long et al. (COLM 2024)](https://openreview.net/forum?id=i2oJjC0ESQ)

| 4k output ↓ / 16k output → | Outside the four | Valid, wrong | Correct | Total |
| --- | ---: | ---: | ---: | ---: |
| Outside the four | 34 | 13 | 4 | 51 |
| Valid, wrong | 8 | 18 | 7 | 33 |
| Correct | 5 | 6 | 1 | 12 |
| Total | 47 | 37 | 12 | 96 |

The net accuracy contributions in percentage points were −1.04 for label space, 0 for format and +1.04 for discrimination. These count changes in greedy correctness, whereas the bit quantities average log probabilities over all items. Identical output categories can also contain changes of token identity.

The [item scores](data/s4_olmo_locations.csv) are a projection of the frozen S4 archive. Select `form=natural` and `arm=11` from the two OLMo prediction files, join to the frozen prompt panel by `(world,item)`, and use the ordered location-token bank in each item to label its four original full-vocabulary log probabilities. The CSV includes the correct location and literal greedy token for each row. The two checkpoints share tokenizer SHA-256 `73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca`. The source files were checked against the run manifests.

| S4 source | SHA-256 |
| --- | --- |
| `cells/olmo_4000.json` | `858f09738a9d4b179a5ea9dcc09b8ab714e32e1620388d72c141da2d465238bd` |
| `cells/olmo_16000.json` | `539159aa3db4aad440dea25d68a3679b22e53da42e40a95de0669ea74474c77d` |
| `olmo_panel.json` | `c5fa7bb1e5691c7203a148cf58ca3b9de60d8f54886768199097a889387ff193` |

Run `python replay_s4_locations.py` in this directory with NumPy installed to reproduce the table, transition counts and paired intervals from the CSV.

## Initial Pythia-1B trajectories

- Ten checkpoints, two prospectively specified studies; twelve fixed randomized worlds per study. Initial retention and structural generalization first meet sustained detection at the 1k checkpoint. A sampled threshold crossing is not an exact emergence time.
- 8k–16k: retention gain change −0.616 bits; generalization +0.503; differential +1.118, simultaneous 95% band [0.826,1.411], 12/12 worlds same direction. The factual costs corroborate the directions. Ordinary loss improves 0.220 bits/native token.
- 16k–32k: matched retention gain increases by 1.722 bits while factual loss increases 2.679→2.741, because the matched control deteriorates. Do not confuse a difference of losses with a better absolute prediction.
- Class/member reversal response differential 16k–32k: +0.725 [0.343,1.107]; class −0.406 and member +0.319 bits.
- No interval satisfies the stronger registered condition of a resolved difference while ordinary loss changes by at most 0.05 bits/native token.
- The exploratory fixed-checkpoint S3a cancellation is omitted from the main narrative. With mapping evidence supplied, adding class evidence saved 0.090 format and 0.233 relevance bits but cost 0.273 discrimination bits; net +0.050 [−0.061,+0.154]. This is a prompt intervention, not a developmental trajectory. The registered class-only magnitude check failed; original joint S3b remained parked.
- Initial trajectory measurement: 2,980 forward passes, 6,083,660 tokens, 1,408.1 s including checkpoint load and integrity checks; maximum singleton/batch difference 5.8e−05 bits.

## Cross-family and seed replication

Two fresh 12-world panels, fixed across runs and checkpoints. Native tokenizer rendering; paired worlds and counterfactuals. R1 = registered opposing retention/generalization; R2 = registered difference in class/member reversal response. Reported verdicts:

| Series | Qualified terminal probes | R1 intervals | R2 intervals |
|---|---|---|---|
| OLMo 2–1B early rerun | gen, class, member | None | 4k–8k; 8k–16k |
| Pythia-410M standard | ret, gen, class, member | None | 4k–8k |
| PolyPythia-410M seed 1 | ret, gen, class, member | 8k–16k | 8k–16k |
| PolyPythia-410M seed 2 | ret, gen, class, member | None | None |
| Pythia-1B original rendering | ret, gen, class, member | 8k–16k | 16k–32k |
| Pythia-1B alternate rendering | ret, gen, member | None | None |

No common qualifying same-direction interval across the three 410M training realizations. OLMo failed the changed-outcome retention gate at 37k (8/12 positive worlds; required 10); R1 is exploratory there. OLMo's R2 at 4k–8k +0.805 [0.306,1.303] consists of class −0.687 and member +0.118; at 8k–16k +0.794 [0.296,1.292] consists of class −0.086 and member +0.708. The smaller individual changes have intervals including zero. These are resolved differences in changes, not evidence of separately resolved opposing changes in each interval. World intervals do not quantify variability across independently trained models.

Reported token exposures estimate 2,097,152 processed tokens/update from published batch sizes; OLMo rerun token counters unavailable. Native-token ordinary loss is compared within runs only. The manuscript plots sampled training steps, with equal display spacing (not uniform time or compute).

## Representation test

Fresh paired Pythia-1B worlds:

| Contrast | Original [simultaneous band] | Alternate [simultaneous band] | Paired alternate−original [95% interval] |
|---|---|---|---|
| R1 8k–16k | +1.114 [0.881,1.346] | −0.024 [−0.256,0.209] | −1.138 [−1.288,−0.996] |
| R2 16k–32k | +0.704 [0.430,0.978] | −0.107 [−0.381,0.167] | −0.811 [−1.027,−0.604] |

Both registered robustness tests fail. Operation position and punctuation changed together, so separate effects are not identified. The alternate rendering failed terminal class-reversal qualification as well. No general representation-invariant capability measurement has been demonstrated.

## Open claims and coordinated release

We have demonstrated incremental diagnosis on a matched task, not general superiority to the harness, reliable two-link use, a universal developmental schedule, an explanation of scaling laws, or incremental prediction of future checkpoints at equal measurement expenditure. The original S1 forecasting investigation did not establish a consistent incremental benefit from the added probes. The software release is in progress separately. Link the immutable release, raw probabilities, protocols, model revisions, tokenization/scoring boundaries, dependency lock, statistical reanalysis and figure generation before coordinated circulation. Retain failed tests. A CPU-only analysis path and a clean inference rerun should be independently checked.
