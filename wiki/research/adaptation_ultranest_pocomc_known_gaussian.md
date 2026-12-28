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

## Result: yes for both

Both samplers were right on all 10 seeds.

| | UltraNest | pocoMC |
|---|---:|---:|
| Right (ln Z and medians) | 10 of 10 | 10 of 10 |
| ln Z error, mean | -0.02 nat | -0.002 nat |
| ln Z scatter (standard deviation) | 0.17 nat | 0.007 nat |
| Largest ln Z error | 0.38 nat | 0.02 nat |
| ln Z error the sampler claims, median | 0.25 nat | 0.007 nat |
| Largest median error | 0.07 sigma | 0.04 sigma |
| Posterior width against the exact width | 0.95 to 1.07 | 0.96 to 1.02 |
| Likelihood evaluations, median | 17.5 thousand | 43.1 thousand |

- **Every run would also pass a much stricter ln Z test**, within 0.4 nat for UltraNest and 0.02 nat for pocoMC.
- **UltraNest is cheaper here.** It needed 2.5 times fewer likelihood evaluations.
- **pocoMC's ln Z is far more precise here.** This is the kind of problem that suits it: its network can copy a Gaussian
  almost perfectly, and its ln Z then comes from drawing from that copy. Do not expect this on a harder shape.
- **The claimed errors are about the right size.** UltraNest's are a little cautious. One pocoMC run of 10 (seed 105) was
  off by 2.4 times its claimed error.

**How it ran.** 11:11 to 11:57 UTC, mostly waiting for a free core. pocoMC spends most of its time training its network,
so a cheap likelihood like this one hides its real cost. No run failed and none was repeated.

**Not covered.** More than one peak, curved shapes, more parameters, a prior with a forbidden region, any setting but the
defaults, or use through PyAutoFit.

Rows and summaries: [2026-12-28_known_gaussian](../../results/sampler_trials/2026-12-28_known_gaussian). To check the exact
answer again: `python scripts/misc/trials/standalone_sampler.py check`.

## A fault in pocoMC: ln Z is too high if the prior forbids part of the space

Found by reading pocoMC 1.2.6 during this trial, then tested after both results above were in. This was not a planned
experiment and it does not change them, because the prior here forbids nothing.

`Sampler._compute_evidence` draws from the trained network, drops the draws which the prior forbids, and then divides by the
number it *kept* instead of the number it *drew*. ln Z then comes out too high by ln(drawn / kept).

The test has two parameters which must be in order, and an exact ln Z. Error in ln Z:

| Forbidden half is in | Seed 1 | Seed 2 | ln(drawn / kept) |
|---|---:|---:|---:|
| the prior | +0.044 +/- 0.001 | +0.068 +/- 0.002 | 0.041, 0.064 |
| the likelihood, as minus infinity | -0.000 +/- 0.003 | -0.005 +/- 0.002 | 0, 0 |

**What to do.** Put a forbidden region in the likelihood, as [the blend trial](adaptation_pocomc_blend.md) does. The error
is small here because the network learns the edge well. It grows with the share of draws that fall outside. Not reported to
pocoMC's authors. Script: `scripts/misc/trials/pocomc_forbidden_prior.py`.
