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
