# Do UltraNest and pocoMC get the right answer when the answer is known?

Suggestions `sampler-ultranest` and `sampler-pocomc`, Adaptation shift 2026-12-28. PyAutoFit cannot run either sampler
today, so each package is called directly by a small script. UltraNest is a nested sampler
([arXiv:2101.09604](https://arxiv.org/abs/2101.09604)). pocoMC moves a cloud of particles from the prior to the
posterior and trains a small neural network to make the moves easier
([arXiv:2207.05660](https://arxiv.org/abs/2207.05660)). Neither needs gradients.

## Plan (committed before the deciding runs)

**Has it been answered already?** No. UltraNest was in PyAutoFit until 2026-04-18 and was removed. I found no recorded
accuracy test of it. An old speed table in PyAutoMind lists pocoMC once, with no ln Z against a known answer.

**The problem.** A Gaussian with 5 correlated parameters and a uniform prior from -10 to 10 on each. The widths along its
principal axes run from 0.2 to 1.0. The axes are rotated at random, once, and the centre is off zero.

**The exact answer.** ln Z = -14.407563 nat, from the closed form. Checked a second way: adding up the same likelihood on
a 5-dimensional grid gives the same number to 1e-8 nat. A 2-dimensional version agrees to 1e-9 nat. Less than 1e-13 of
the posterior lies outside the prior box.

**Settings.** The defaults of each package, unchanged.

| | UltraNest 4.6.3 | pocoMC 1.2.6 |
|---|---|---|
| Size | at least 400 live points | 512 effective and 256 active particles |
| Stops when | ln Z error below 0.5, 400 effective samples, 1 % of the evidence left | 4096 effective samples |
| Evidence | its own bootstrapped `logz` | 4096 extra draws from the trained network |

Python 3.12, numpy 2.5.5, scipy 1.18.1, torch 2.16.0, zuko 1.6.0, in a virtual environment without PyAutoFit.

**Runs.** Seeds 100 to 109 for each sampler, one process per seed, one core. Seed 900 was run once for each to test the
script. It was right for both and is not counted.

**Rule, for each sampler.** A run is right when its ln Z is within 1 nat of the exact value and every median is within
0.5 posterior sigma of the exact centre. This is stricter than the suggestion, which asks for ln Z alone. Yes: at least 9
of 10 right. No: 5 or fewer. Otherwise unclear. A failed run, or one with no row, counts as wrong.

**Also reported.** Likelihood evaluations, counted by the script itself, as the cost. The scatter of ln Z against the
error each sampler claims.

**Stop.** 10 seeds for each sampler, or 30 minutes of running for each.

**Limits.** One easy problem: one peak, 5 parameters, no curved shapes. Passing shows that the package works as we call it.
It does not show that it is good on our real problems. Wall times are from a busy shared machine and are not evidence.
