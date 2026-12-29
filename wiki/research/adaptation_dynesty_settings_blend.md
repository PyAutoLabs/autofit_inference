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

All ten kept the posterior. Runs were dropped once a setting could no longer reach 0.6 nat over four seeds. For 60 steps
that left out only seed 903, where it would have needed an error below 0.2 nat. The chosen setting is 400 live points and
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
