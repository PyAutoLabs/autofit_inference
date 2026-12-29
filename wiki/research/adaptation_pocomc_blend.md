# Is pocoMC reliable on the blended three Gaussians?

Adaptation shift 2026-12-28. This is the harder step after
[the trial on a known Gaussian](adaptation_ultranest_pocomc_known_gaussian.md), where pocoMC was right on 10 of 10 seeds.

## Plan (committed before the deciding runs)

**Has it been answered already?** No. I found no pocoMC run on this problem.

**Question.** Does pocoMC 1.2.6 at its defaults pass the committed judge `gaussian_x3@2` on `gaussian_x3_blend`?

**Experiment.** Realisation 1, seeds 200 to 209, one process per seed, one core, called directly and not through
PyAutoFit. The model, priors and likelihood are written again in plain numpy. They match the committed best-fit log
likelihood to 1e-8. A point that breaks the centre order gets a likelihood of minus infinity, as the pocoMC
documentation allows. The judge is the committed one, unchanged, with the `numpy` reference.

**The reference was checked a second way.** The reference ln Z (138.853 nat) comes from long Nautilus runs, and the
Dynesty runs beside it disagreed. Importance sampling around the best fit gives 138.874 +/- 0.010 nat, with no nested
sampler involved. So the reference is good to about 0.02 nat, far inside the 1 nat tolerance.

**The order of the centres costs ln 6 of ln Z.** Every sampler that counts the forbidden volume reports an ln Z lower by
1.792 nat. This is measured for pocoMC on a near-constant likelihood, with the committed 0.1 nat window. If the
measurement fails, ln Z cannot be judged and the outcome is unclear.

**Rule.** The same as for the known Gaussian. Yes: at least 9 of 10 seeds accepted. No: 5 or fewer, which is certain
once 5 are rejected. Otherwise unclear. A run that fails counts as rejected.

**Time.** The pilot run (seed 900, accepted, not counted) took 9 minutes and 205 thousand likelihood evaluations. Ten
seeds need about 90 minutes, and one question may use about 30. So this shift runs the seeds in order from 200 and stops
after about 30 minutes of running. Seeds that are not reached are open, not rejected. With seeds still open the outcome
is unclear, unless 5 have already been rejected. Another session can finish the rest.

**Also reported.** Likelihood evaluations, set against the committed scored runs of Nautilus on the same realisation.

**Limits.** One realisation, one setting, 10 parameters, one peak. Most of the wall time is pocoMC training its network,
on a shared machine, so wall times are not evidence.

## Result (2026-12-29): unclear, because the ln 6 check failed

The rule needs the ln 6 cost of the centre order to be measured. It was measured once, and the measurement failed. So the
committed judge does not rule on any seed: 0 accepted, 0 rejected, 10 without a verdict. Five of the ten seeds were run.

| Seed | ln Z error, *if* the ln 6 is exact | Claimed ln Z error | Likelihood evaluations | Run on |
|---|---:|---:|---:|---|
| 200 | +0.12 nat | 0.05 nat | 163 thousand | 2026-12-28 |
| 201 | +0.02 nat | 0.10 nat | 210 thousand | 2026-12-28 |
| 202 | -0.13 nat | 0.17 nat | 190 thousand | 2026-12-28 |
| 203 | +0.04 nat | 0.07 nat | 170 thousand | 2026-12-29 |
| 204 | +0.06 nat | 0.06 nat | 217 thousand | 2026-12-29 |
| 205 to 209 | open | | | not reached |

- **The rest of each run looks right.** The medians are within 0.06 reference sigma, the widths within 5 % of the
  reference, and each run found the one peak. With an exact ln 6 all five would pass every criterion. That is an
  assumption here, not a measurement, so they are not counted as accepted.
- **It is not cheap.** The median is 190 thousand likelihood evaluations. In the committed scored runs, Nautilus with 100
  live points passed on 50 of 50 seeds of this same realisation with a median of 19 thousand, about 10 times fewer.

## A finding of its own: pocoMC got the near-constant likelihood wrong

The check gives pocoMC a likelihood that is 1 almost everywhere, once with the centre order and once without. A
likelihood of minus infinity in the forbidden volume leaves exactly 1/6 of the prior, so ln Z should fall by 1.79 nat.

| Seed 0 | ln Z found | Claimed error | ln Z expected |
|---|---:|---:|---:|
| Without the centre order | -0.04 nat | 0.02 nat | 0.00 nat |
| With the centre order | **+0.50 nat** | **1.58 nat** | -1.79 nat |
| Difference | +0.55 nat | | -1.79 nat |

An ln Z above 0 is impossible here, because the likelihood is never above 1. So +0.55 is an error, not another way of
counting the forbidden volume.

**What could explain it. None of these was tested.**

- One unlucky run. It claims an error of 1.58 nat on itself, so it is 1.5 of its own errors from the right answer. pocoMC
  averages weighted draws from its network, and one draw with a huge weight can do this.
- A hard case. The allowed region is a wedge with sharp edges that fills the whole prior, and the network must copy it. On
  the real problem the peak sits well inside the allowed region.
- A fault in our script. I read it and found none. The prior is the full box, the forbidden points get minus infinity, and
  pocoMC keeps those draws in its average. The same code without the order is right to 0.04 nat. Reading is not a test.

The blend seeds agree with the reference to between 0.02 and 0.13 nat. That does not show that the check was a fluke, and
the failed check does not show that the blend seeds are wrong.

## How it ran

- **2026-12-28.** 12:20 to 12:50 UTC, seeds 200 to 202, stopped at the planned 30 minutes. A first try at the ln 6 check
  was cut off after 4 minutes, before it gave a number.
- **2026-12-29.** 15:24 to 16:06 UTC, the ln 6 check and then seeds 203 and 204. No run failed.
- **Stopped early (written 15:46 UTC, while seed 204 was running).** The ln 6 check had failed, so by the committed rule
  the outcome could only be unclear or no. Seed 204 was the last one run, and the time went to UltraNest. Seeds 205 to 209
  are open, not rejected. The check was not repeated with other seeds to replace the failed one.
- **Time.** Seed 203 took 14 minutes on the busy machine, not 9. Seed 204 was paused for 8 minutes in the middle, waiting
  for a core, so its wall time is not usable. Its evaluations are not affected.

**To settle it.** More of these seeds cannot turn this card into a yes. A new card is needed, with an ln 6 check that
pocoMC can do and that is fixed beforehand. One idea is a peak with a known ln Z inside the allowed region.

The `log_evidence_smc` number in the rows of seeds 200 to 202 is an intermediate value inside pocoMC, not an ln Z
estimate. Ignore it.

Rows: [2026-12-28_blend](../../results/sampler_trials/2026-12-28_blend). UltraNest on the same problem has
[its own note](adaptation_ultranest_blend.md).
