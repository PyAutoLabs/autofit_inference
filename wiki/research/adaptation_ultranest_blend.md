# Can UltraNest get the blended three Gaussians right with a step sampler?

Suggestion `sampler-ultranest-blend`, Adaptation shift 2026-12-29. UltraNest was right on 10 of 10 seeds on
[a known Gaussian](adaptation_ultranest_pocomc_known_gaussian.md). On this harder problem its defaults had not finished
after 10 minutes, and the package itself advised a step sampler. A step sampler finds each new point by a short walk from
an old one, instead of drawing from a region around all of them.

**Answer: no, not with 20 steps.** 3 of 6 seeds were rejected, all because ln Z was too low. The parameters were right
every time. Two extra runs with 40 steps look better, but two runs settle nothing.

## Plan (committed before the deciding runs)

**Has it been answered already?** No. The [pocoMC note](adaptation_pocomc_blend.md) has one unfinished UltraNest pilot.

**Question.** Does UltraNest 4.6.3 with its slice step sampler pass the committed judge `gaussian_x3@2` on
`gaussian_x3_blend`?

**Setting.** `SliceSampler` with 20 steps for each new point, which is 2 per parameter, and the direction the package
recommends when in doubt (`generate_mixture_random_direction`). Everything else is the default, so at least 400 live
points.

**Pilots (not counted).** The ln Z errors take the ln 6 below as exact.

| Setting | Seed | ln Z error | Claimed error | Likelihood evaluations | Time |
|---|---:|---:|---:|---:|---:|
| 20 steps | 900 | -0.79 nat | 0.47 nat | 2.1 million | 5.6 minutes |
| 20 steps, vectorised with 100 walkers | 901 | +0.78 nat | 0.75 nat | 6.2 million | 2.5 minutes |
| 40 steps, vectorised with 100 walkers | 902 | +1.01 nat | 0.54 nat | 18.9 million | 4 minutes |

The plain form was chosen for its lower cost in evaluations. More steps might be more accurate, but 40 plain steps would
take about 11 minutes a seed. The choice was made after seeing these errors, on this same problem.

**Experiment.** Realisation 1, seeds 200 to 205, one process per seed, one core, called directly and not through PyAutoFit.
The model, judge and reference are those of the pocoMC card. A point that breaks the centre order gets -1e99, because
UltraNest refuses minus infinity.

**The order of the centres should cost ln 6 of ln Z.** This is measured first, once, with this same setting, on the
near-constant likelihood (seed 0) and with the committed 0.1 nat window. If it fails, ln Z cannot be judged and the outcome
is unclear.

**Rule.** Yes: 6 of 6 accepted. No: 3 or more rejected. Otherwise unclear. A run that fails counts as rejected.

**Time.** The set is 6 seeds and not 10, because that is what fits: about 6 minutes each, plus waiting for a core. They
run in order, and none starts after 17:20 UTC. The shift cuts a command at 15 minutes. A seed that is cut or not reached is
open, not rejected. With a seed open there can be no yes.

**Prediction.** The ln 6 check passes. 5 or 6 of the 6 are accepted, so yes or unclear. Any rejection is on ln Z, because
400 live points leave a scatter of about 0.4 nat. The cost is about 100 times that of Nautilus.

**Also reported.** Likelihood evaluations, against the committed scored Nautilus rows on the same realisation (100 live
points: 50 of 50 accepted, median 19 thousand).

**Limits.** One realisation, one setting, one peak. Six passes out of six would still allow a true success rate as low as
61 % (Wilson 95 % interval). Wall times are from a busy shared machine and are not evidence.

## Follow-up, not deciding (committed 2026-12-29 before it ran)

Written after seeds 200 to 204 gave 3 rejections, which already makes the outcome no. Every ln Z was low or right, and
none was clearly high. UltraNest's own check found that only 46 to 47 % of the walks went far enough. It asks for more than half, and
otherwise advises doubling the steps.

So the same setting is run with 40 steps (`slice_40`) on seeds 300 and 301, as far as the clock allows, none starting after
17:20 UTC. The ln 6 is taken from the 20-step check. One or two seeds cannot show that 40 steps are reliable. They can only
show whether it is worth a card.

## Result: no

The ln 6 check passed: a difference of -1.82 nat, against -1.79 expected. All 6 seeds ran, and 3 were rejected. The rule
says no from 3 rejections.

| Seed | Steps | Judge | ln Z error | Claimed error | Walks that went far enough | Likelihood evaluations |
|---|---:|---|---:|---:|---:|---:|
| 200 | 20 | rejected | -1.06 nat | 0.68 nat | 47 % | 2.09 million |
| 201 | 20 | accepted | -0.80 nat | 0.49 nat | 46 % | 2.13 million |
| 202 | 20 | rejected | -1.86 nat | 0.69 nat | 46 % | 2.18 million |
| 203 | 20 | rejected | -2.65 nat | 0.43 nat | 46 % | 2.20 million |
| 204 | 20 | accepted | +0.05 nat | 0.57 nat | 47 % | 2.09 million |
| 205 | 20 | accepted | -0.89 nat | 0.52 nat | 45 % | 2.15 million |
| 300 | 40 | not judged | -0.39 nat | 0.67 nat | 58 % | 4.19 million |
| 301 | 40 | not judged | +0.31 nat | 0.68 nat | 58 % | 4.09 million |

- **Only ln Z fails.** With 20 steps the mean error is -1.20 nat and the scatter 0.94 nat. Seed 203 is off by 6 times its
  claimed error. UltraNest's other built-in test, on insertion order, passed on every seed, so it gave no warning.
- **The parameters are right.** On all 6 seeds the medians are within 0.05 reference sigma, the widths within 5 %, and the
  one peak is found.
- **It is very expensive.** The median is 2.1 million likelihood evaluations. Nautilus with 100 live points was accepted on
  50 of 50 seeds of this realisation with a median of 19 thousand, about 110 times fewer.
- **Walks that are too short are the likely cause, but this is not shown.** The package asks for more than half of the walks
  to go far enough. 20 steps fell just short, 40 steps passed, and both 40-step runs are within 0.4 nat. That cost twice as much.

**How it ran.** 16:29 to 17:15 UTC. No run failed and none was cut. The two 40-step runs were planned after 5 seeds were in.

**Not tested.** Whether 40 or more steps are reliable. More live points, other directions, other realisations, the
separated Gaussians, or use through PyAutoFit. The ln 6 check never took a step, because the near-constant likelihood stops
at once. So it checks how the forbidden volume is counted, and not the walks.

**The vectorised form.** Its two pilots were 0.8 and 1.0 nat too high and used 3 to 9 times the evaluations. That is two
seeds, and the cause was not looked for.

Rows: [2026-12-29_blend](../../results/sampler_trials/2026-12-29_blend). To repeat one seed:

```bash
python scripts/misc/trials/standalone_blend.py run ultranest 200 --settings slice_20 --results-root <a new folder>
```
