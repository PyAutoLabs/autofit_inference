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
