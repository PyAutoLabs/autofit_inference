# Would other settings make NSS reliable on the blended three Gaussians?

Suggestion `settings-nss`, Adaptation shift 2026-12-27.

## Plan (committed before the deciding runs)

**Why the old setting is rejected.** Read from the 250 wave-2 rows (200 live points, 50 steps):

- 92 were rejected. All 92 missed the log evidence (ln Z) by more than 1 nat, and 90 failed on nothing else.
- Leaving out the two runs that failed completely, ln Z is right on average (within 0.13 nat on each of the five
  realisations). It scatters by 0.9 to 1.2 nat from seed to seed.
- A scatter of 1.1 nat around the right answer puts about 63 % of runs within 1 nat. That is the observed rate.

So NSS is not biased here. Its ln Z is too noisy for a 1 nat test. Counting noise alone gives about 0.57 nat for 200 live
points on this problem, so part of the scatter comes from somewhere else.

**Pilot (not used in the decision).** Seeds 901 to 906, two ways to spend about 4 times the likelihood evaluations:

| Setting | ln Z error, root mean square | Accepted |
|---|---:|---:|
| 800 live points, 50 steps | 0.70 nat | 6 of 6 |
| 200 live points, 200 steps | 0.86 nat | 4 of 6 |

Six seeds cannot separate these two. Theory prefers live points: the counting noise falls as one over the square root
of their number, and extra steps do not reduce it. Seeds 900 and 907 to 909 were used to test the scripts and time them.

**Question.** Is NSS accepted more often with 800 live points than with 200, all else equal?

**Experiment.** One change: `n_live` 200 to 800. Steps stay at 50 and `num_delete` at 50. Both settings run on
`gaussian_x3_blend`, realisation 1, on seeds 100 to 119 (wave 2 and the release check used 0 to 49). The runs alternate
and the setting that goes first swaps each seed. JAX CPU, one core, PyAutoFit `4a08ecce0`, committed judge
`gaussian_x3@2`. Search plots are off in both arms.

**Rule (the card's).** Yes: at least 5 more seeds accepted. No: 1 or fewer more. Otherwise unclear. A failed run counts
as rejected. If the 30 minutes run out first, seeds without both runs are left out and the same rule applies.

**What to expect.** If the scatter halves, about 93 % of new runs pass against 63 % of old ones. That is a gain of 6 in
20, so chance alone could turn a real improvement into an unclear.

**Also reported.** ln Z scatter, likelihood evaluations and wall time. The new setting should cost about 4 times more.

**Stop.** 20 seeds at each setting, or 30 minutes of running.

**Limits.** One problem with 10 parameters, one realisation, one changed setting. The machine is shared, so wall times are
rough. The reference ln Z comes from long Nautilus runs.

## Result: yes

NSS with 800 live points was accepted on 19 of 20 seeds, against 13 of 20 with 200. The gain is 6, and the rule asked
for 5.

| | 200 live points | 800 live points |
|---|---:|---:|
| Accepted | 13 of 20 | 19 of 20 |
| Wilson 95 % interval | 43 to 82 % | 76 to 99 % |
| ln Z scatter (standard deviation) | 1.78 nat | 0.51 nat |
| Mean ln Z error | -0.70 nat | -0.06 nat |
| Largest ln Z error | 6.46 nat | 1.01 nat |
| Likelihood evaluations, median | 2.10 million | 9.62 million |
| Sampling wall time, median | 6.1 s | 26.1 s |
| Whole fit, median | 13.0 s | 42.8 s |
| Whole-fit time per accepted answer | 20.0 s | 45.2 s |

- Every rejection, old or new, was on ln Z alone. All 40 posteriors passed.
- Six seeds passed only with 800 live points, and none passed only with 200. Seed 116 failed with both; the new
  setting missed by 0.01 nat. An exact paired test gives p = 0.03.
- The old setting's 65 % agrees with its 63 % in wave 2, so the comparison is like for like.
- One old run (seed 106) was wrong by 6.5 nat, which raises the old scatter.

**What it costs.** The new setting needs 4.6 times the likelihood evaluations. Per accepted answer it took 2.3 times the
wall time. It is more reliable, not cheaper. If only the posterior matters, 200 live points already did the job on
these 20 seeds.

**The same cost spent differently.** This was looked at after the result and decides nothing. Averaging ln Z over 4
wave-2 runs at 200 live points, in random groups, lands within 1 nat about 90 % of the time. So much of the gain comes
from spending more evaluations, not from something special about 800 live points.

**How it ran.** 10:59 to 11:29 UTC, of which about 10 minutes were spent waiting for another agent's quiet window. An
earlier start was stopped after a few seconds because it was not pinned to this agent's core. Its one killed row was
deleted and seed 100 was run again from the beginning. Wall times are from a busy shared machine, with search plots off.
They are not reference speeds.

**Not covered.** Other realisations, other problems, more than 10 parameters, or any other setting beyond the pilot.
NSS exposes no convergence test, so every row is `not_assessed` for convergence.

Rows and summary: [2026-12-27_nss](../../results/settings_trials/2026-12-27_nss).
