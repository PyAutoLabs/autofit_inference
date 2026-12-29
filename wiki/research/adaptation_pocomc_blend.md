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

## Result: unclear, because only 3 of the 10 seeds were run

**The ln 6 check was not done.** The plan asks for it to be measured, and no core was free for it before the shift
ended. A first try during the pilot was cut off after 4 minutes, before it gave a number. So the committed judge cannot
rule on ln Z yet, and these three seeds are not counted as accepted. The table takes ln 6 as exact, which is what a
likelihood of minus infinity should give.

| Seed | ln Z error, taking the ln 6 as exact | Claimed ln Z error | Likelihood evaluations |
|---|---:|---:|---:|
| 200 | +0.12 nat | 0.05 nat | 163 thousand |
| 201 | +0.02 nat | 0.10 nat | 210 thousand |
| 202 | -0.13 nat | 0.17 nat | 190 thousand |

- **Nothing has gone wrong yet.** The medians are within 0.05 reference sigma and the widths within 3 % on every
  parameter, and each run found the one peak. If the ln 6 is taken as exact, all three runs pass every criterion of the
  committed judge. The pilot did too.
- **Three seeds say little about reliability.** Three passes out of three still allow a true success rate as low as 44 %
  (Wilson 95 % interval).
- **It is not cheap.** The median is 190 thousand likelihood evaluations. In the committed scored runs, Nautilus with 100
  live points passed on 50 of 50 seeds of this same realisation with a median of 19 thousand. So even if pocoMC proves
  reliable, Nautilus gets the same answer here for about 10 times fewer evaluations.

**How it ran.** 12:20 to 12:50 UTC, seeds 200 to 202 in order, stopped at the planned 30 minutes. No run failed.

**To finish it.** Measure the offset, run seeds 203 to 209, then report:

```bash
python scripts/misc/trials/standalone_blend.py offset pocomc --results-root results/sampler_trials/2026-12-28_blend
python scripts/misc/trials/standalone_blend.py run pocomc 203 --results-root results/sampler_trials/2026-12-28_blend
python scripts/misc/trials/standalone_blend.py report pocomc --results-root results/sampler_trials/2026-12-28_blend
```

The `log_evidence_smc` number in these three rows is an intermediate value inside pocoMC, not an ln Z estimate. Ignore it.

**UltraNest on the same problem was not tested.** There is no card and no deciding run. In one pilot at its defaults
(seed 900) it had not finished after 10 minutes, and it was stopped. The package warned that drawing from its region had
become inefficient and advised a step sampler. That is the setting to try first.

## 2026-12-29: the ln 6 measurement failed

Committed before seeds 203 to 209 were finished. The rule above is not changed.

The measurement ran once, to the end, as planned (seed 0, 6 minutes). It gave a difference of +0.55 nat. The two values
the committed window allows are 0 and -1.79 nat, each to within 0.1. So it matches neither, and it is not validated.

The run with the centre order claims an error of 1.58 nat on its own ln Z. The run without it claims 0.02 nat and is right.
So this is a noisy answer, not a different way of counting.

**What this means under the rule.** The plan says that ln Z then cannot be judged and the outcome is unclear. That holds
whatever seeds 203 to 209 give, unless 5 seeds are rejected for another reason. The measurement is not repeated with other
seeds until one passes. The seeds are still run, because the card asks for all 10 and they show how pocoMC behaves.

**Time.** Seed 203 took 14 minutes on the busy machine, not 9. This shift cuts every command at 15 minutes. A seed cut
that way is the shift's limit and not a pocoMC failure, so it is open and has no row. Written while seed 204 was running.

**Stopped early (2026-12-29, 15:46 UTC, while seed 204 was running).** The ln 6 check failed, so by the committed rule the
outcome can only be unclear or no. Seed 204 is the last one run, and the time goes to
UltraNest. Seeds 205 to 209 are not reached: they are open, not rejected.

Rows: [2026-12-28_blend](../../results/sampler_trials/2026-12-28_blend).
