# Would other settings make DynestyStatic reliable on the blended three Gaussians?

Suggestion `settings-dynesty-static`, Adaptation shift 2026-12-29.

## Plan (committed before the deciding runs)

**Why the old setting is rejected.** Read from the 250 wave-2 numpy rows (200 live points). The 250 JAX rows repeat the
same seeds and give the same counts.

- 214 were rejected. All 214 missed the log evidence (ln Z) by more than 1 nat, and 183 failed on nothing else.
- The other 31 also lost the posterior: they ended on a wrong solution, with ln Z up to thousands of nats too low.
- Leaving those 31 out, ln Z is both biased and noisy: 2.9 nat too low on average (median 2.1), with a standard
  deviation of 5.1 nat. Counting noise alone should give about 0.5 nat.
- More live points alone do not cure it. The reference runs used 1000, and only 6 of the 15 numpy ones are within 1 nat.
  The worst is 6.2 nat too low.

**Suspected cause.** With 10 parameters, dynesty finds each new point by a random walk. PyAutoFit sets 5 steps
(`walks=5`). dynesty's own rule is 20 plus the number of parameters, so 30 here. After 5 steps the new point is still
close to the live point it started from, so the live points are not independent.

**Pilot (not used in the decision).** Rule written first: the cheapest setting with a root mean square ln Z error of
0.6 nat or less, else the smallest error.

| Setting | Seeds run | ln Z errors | Evaluations |
|---|---|---|---:|
| 200 live points, 30 steps | 900, 901 | +1.40, +2.12 | 348,000 |
| 200 live points, 60 steps | 900 to 902 | +0.29, +1.15, +1.19 | 703,000 |
| 200 live points, 13 random slices | 900 | +1.20 | 830,000 |
| 400 live points, 30 steps | 900 to 903 | -0.19, +0.34, +0.83, -0.63 | 706,000 |

All ten kept the posterior. Runs were dropped once a setting could no longer reach 0.6 nat over four seeds. The chosen setting is 400 live points and
30 steps (0.56 nat). Four seeds are few, and one that passed by luck would look the same. Seed 890 timed the scripts.
Another worker deleted files in the same scratch folder during the pilot. Every row used here was checked: complete,
not resumed, and with a normal number of evaluations.

**Question.** Is DynestyStatic accepted more often with 400 live points and 30 walk steps than with its wave-2 setting?

**Experiment.** New setting `nlive_400_walks_30` against `nlive_200` (5 steps). This is one named setting but two changed
values. Both run on `gaussian_x3_blend`, realisation 1, seeds 100 to 119 (wave 2 used 0 to 49), alternating, and the one
that goes first swaps each seed. JAX CPU, one core, dynesty 2.1.5, PyAutoFit `a37c4be7e`, committed judge
`gaussian_x3@2`, plots off.

**Rule (the card's).** Yes: at least 5 more seeds accepted. No: 1 or fewer more. Otherwise unclear. A failed run counts
as rejected. If time runs out first, seeds without both runs are left out and the same rule applies.

**Stricter word for "reliable".** A yes to the rule only says that it is better. It is called reliable only if it is also
accepted on at least 80 % of its seeds.

**What to expect.** The old setting passed 6 of 50 on this realisation, so about 2 of 20. The new one should pass about
17 of 20.

**Also reported.** ln Z bias and scatter, wall time, and likelihood evaluations beside the committed Nautilus rows on
the same realisation. Nautilus with 100 live points passed 50 of 50 there with a median of 19,100 evaluations.

**Stop.** 20 seeds at each setting, or no new run after 17:15 UTC.

**Limits.** One problem with 10 parameters, one realisation. The two changed values are not separated in the deciding
runs. The machine is shared, so wall times are rough.

## Result: yes, it is better, but it is still not reliable

With 400 live points and 30 steps, 10 of 15 seeds were accepted, against 3 of 15 with the wave-2 setting. The gain is 7,
and the rule asked for 5. But 67 % is below the 80 % set above, so it does not count as reliable.

| | 200 live points, 5 steps | 400 live points, 30 steps |
|---|---:|---:|
| Accepted | 3 of 15 | 10 of 15 |
| Wilson 95 % interval | 7 to 45 % | 42 to 85 % |
| Kept the posterior | 12 of 15 | 15 of 15 |
| Mean ln Z error, runs that kept the posterior | -3.25 nat | +0.11 nat |
| ln Z scatter (standard deviation), same runs | 4.9 nat | 1.06 nat |
| Largest ln Z error, same runs | 12.5 nat | 2.2 nat |
| Likelihood evaluations, median | 64 thousand | 705 thousand |
| Whole fit, median | 25 s | 190 s |

- **The bias is gone, the noise is not.** All five rejections of the new setting were on ln Z alone, three too high and
  two too low. The scatter of 1.06 nat is two to three times what counting noise should give for 400 live points
  (about 0.4 nat). So the points are probably still not independent after 30 steps. That was not tested.
- **The pilot was too hopeful.** It passed 4 of 4 with an error of 0.56 nat. The plan expected about 85 %.
- **The pairs.** Nine seeds passed only with the new setting and two only with the old one. An exact paired test gives
  p = 0.07, so this is good evidence and not proof.
- **Time ran out at 15 of the 20 seeds.** The plan allowed that, and the stop was set by the clock at a seed boundary.
  But the missing five could have changed the answer: in the worst case the gain would have been 2.

**Nautilus is the better choice here.** Committed wave-2 rows, same realisation, 50 seeds each:

| Search | Accepted | Evaluations, median |
|---|---:|---:|
| Nautilus, 100 live points | 50 of 50 | 19 thousand |
| Nautilus, 200 live points | 50 of 50 | 30 thousand |
| DynestyStatic, 400 live points, 30 steps | 10 of 15 | 705 thousand |

The new setting needs 37 times the evaluations of Nautilus with 100 live points and still fails a third of the time.
Nautilus took 253 s per fit on RAL. That cannot be compared with 190 s here, because the machines differ. Its own work
dominates on this very cheap likelihood; on an expensive one the evaluations would.

**What this means for PyAutoFit.** The default of 5 steps is well below dynesty's own rule, and the PyAutoFit search
cookbook shows 25. Changing the default is a separate decision: `walks` is part of the search identifier, so existing
Dynesty fits would no longer resume into their folders. Nothing was changed. If only the posterior matters, the new
setting kept it on 15 of 15 seeds against 12 of 15.

**How it ran.** 15:55 to 17:13 UTC on a busy shared machine, plots off. Wall times are not reference speeds.

**Not covered.** How much comes from the steps and how much from the live points: the deciding runs changed both. More
than 30 steps with 400 live points. Other realisations or problems. DynestyDynamic was not run. Its 250 wave-2 rows
look alike: all 191 rejections missed ln Z, and it uses the same 5 steps. PyAutoFit exposes no stopping flag, so every
row is `not_assessed` for convergence.

Rows and summary: [2026-12-29_dynesty_static](../../results/settings_trials/2026-12-29_dynesty_static).
