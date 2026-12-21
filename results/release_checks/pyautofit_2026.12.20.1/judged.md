# Release check: af.NSS n_live_200_mcmc_steps_50 on gaussian_x3_blend data_seed1 at PyAutoFit 2026.12.20.1

Card: PyAutoInsight `tasks/nss_blend_release_check.md` (campaign `gaussian-x3-release-drift`).
PyAutoFit commit in every row: 6bbd287fd52761bb9584f5df5962a8b500c69048 (tag 2026.12.20.1).
Seeds not started before the cap are not judged runs and are excluded from n; a run killed mid-way counts rejected.
Config `local_jax_cpu_fp64` (jax_cpu fp64, warm compile cache), laptop CPU, search seeds 0-29, one run each,
`--wave 2 --release-check`. Verdicts are the runner's write-time `gaussian_x3@2` verdicts against the committed
`results/reference/gaussian_x3_blend/jax_cpu` reference. Wall is the search's `wall_s`.

| seed | verdict | reason | wall (s) |
|---|---|---|---|
| 0 | rejected | (c) ln Z_norm 137.146 vs ref 138.855 | 18.1 |
| 1 | accepted | all criteria passed | 14.5 |
| 2 | rejected | (c) ln Z_norm 137.463 vs ref 138.855 | 13.5 |
| 3 | accepted | all criteria passed | 13.0 |
| 4 | accepted | all criteria passed | 19.9 |
| 5 | rejected | (c) ln Z_norm 137.011 vs ref 138.855 | 44.5 |
| 6 | accepted | all criteria passed | 27.3 |
| 7 | rejected | (c) ln Z_norm 141.188 vs ref 138.855 | 25.8 |
| 8 | accepted | all criteria passed | 28.3 |
| 9 | rejected | (c) ln Z_norm 140.229 vs ref 138.855 | 20.9 |
| 10 | accepted | all criteria passed | 27.5 |
| 11 | accepted | all criteria passed | 20.3 |
| 12 | rejected | (c) ln Z_norm 140.117 vs ref 138.855 | 24.4 |
| 13 | rejected | (c) ln Z_norm 139.942 vs ref 138.855 | 25.3 |
| 14 | accepted | all criteria passed | 29.3 |
| 15 | accepted | all criteria passed | 31.2 |
| 16 | rejected | (c) ln Z_norm 136.088 vs ref 138.855 | 23.4 |
| 17 | accepted | all criteria passed | 25.3 |
| 18 | accepted | all criteria passed | 23.3 |
| 19 | accepted | all criteria passed | 30.4 |
| 20 | rejected | (c) ln Z_norm 140.316 vs ref 138.855 | 27.4 |
| 21 | rejected | no row: killed by the 30-minute cap mid-run (counted rejected) | - |
| 22 | not judged | not started: the 30-minute pilot cap ran out (excluded from n) | - |
| 23 | not judged | not started: the 30-minute pilot cap ran out (excluded from n) | - |
| 24 | not judged | not started: the 30-minute pilot cap ran out (excluded from n) | - |
| 25 | not judged | not started: the 30-minute pilot cap ran out (excluded from n) | - |
| 26 | not judged | not started: the 30-minute pilot cap ran out (excluded from n) | - |
| 27 | not judged | not started: the 30-minute pilot cap ran out (excluded from n) | - |
| 28 | not judged | not started: the 30-minute pilot cap ran out (excluded from n) | - |
| 29 | not judged | not started: the 30-minute pilot cap ran out (excluded from n) | - |

Accepted 12 of 22 judged (54.5%); Wilson 95% interval [0.347, 0.731].
Wave 2 at pin df6d218f10cd: 158/250, Wilson 95% [0.571, 0.689].
The card's frozen protocol turns these counts into a proposed verdict after the merge; this table records none.
