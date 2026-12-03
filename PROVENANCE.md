# Experimental lineage

The package was extracted from the code used in the following runs. The paths refer to the original VM archive. The portable library contains the formulas and reusable world builders. The archive contains the original frozen prompts, checkpoints, gates, numeric settings, and results.

| Portable code | Original run and implementation |
|---|---|
| `lenses/retention` | `s2a1-recurrence-20261201/run.py` rendering, matched literal controls, and world construction. The two 8-cycles come from `s2a-grid-20261201/worlds.py`. |
| `lenses/generalization` | `s2a2-structural-20261201/run.py` held-out inputs, token matching, and nested evidence doses. |
| `lenses/relevance` | `s3-investigative-design-20261201/freeze_panels.py` class and mapping interventions and whole-world renderings, with the conditional prior argument checked in `preflight_v11.py`. |
| `lenses/composition` | `s4-babilong-20261201/worlds_s4.py` factorial maps, paired renderings, and independent link rewires. |
| Coding decomposition | `s3-investigative-design-20261201/score_class_v11.py` and `s4-babilong-20261201/analyze_s4.py`. |
| Factorial, directed response, and paired inference | `s4-babilong-20261201/analyze_s4.py` and `learning-trajectories-20261201/analyze.py`. |

The S2 examples use the active-coordinate readout audited for the trajectory study. If the active coordinate is second, the true first coordinate is part of the prefix. The S3 example checks the exact class/rank posterior by grouping render-equivalent nuisance assignments. The S4 example counts compatible object-to-holder and holder-to-location permutations. The two literal lookup controls have no oracle result in the example. Their matched target recurrence tests the readout.

The adapter uses lm-eval's `Instance` and `LM.loglikelihood` API. The original hardware and checkpoint job scripts remain in the archive. In particular, the harness backend controls forward precision and batching for a package run. A new run needs its own registered thresholds and numerical checks.

During extraction, the builders reproduced 6,144 archived prompts and target assignments across S2, S3a, and S4. The portable analysis reproduced the S4 factorial means and intervals and both families of simultaneous trajectory bands. The QA2 runner completed 256 measurements through the lm-eval 0.4.13 Hugging Face backend with a tiny CPU model. That last run is a software check.
