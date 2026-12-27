# Would other settings make SMC reliable on the blended three Gaussians?

Suggestion `settings-smc`, Adaptation shift 2026-12-27. SMC (sequential Monte Carlo) moves a cloud of particles from the
prior to the posterior through a series of temperatures.

## Plan (committed before the deciding runs)

**Why the old setting is rejected.** Read from the 250 wave-2 rows at the default setting:

- All 250 ran to the end, and all 250 failed on the medians, the widths and the residuals. 225 also missed the mode.
- In 243 of them every particle ended at one single point: all ten widths are exactly zero.
- A pilot run shows why. The share of accepted moves falls to 0.000 by the last temperatures. The particles stop moving
  and are only copied.

**Suspected cause.** The default step is one fixed size, about 0.16 prior widths per move. The tightest parameter,
`g0.centre`, is about 1800 times narrower than its prior. So the step is far too big near the end.

**Pilot (seeds 900 to 902, not used in the decision).** 19 runs:

| Change | Accepted |
|---|---:|
| Default setting, or only more particles (1024) | 0 of 2 |
| Default kernel (MALA) with a smaller step, with 256 to 2048 particles and 5 to 1000 moves | 0 of 10 |
| HMC kernel, 1024 particles, 10 moves of 50 steps, step 0.001 | 1 of 2 |
| HMC kernel, 512 or 1024 particles, 5 moves of 200 steps, step 0.0005 or 0.001 | 5 of 5 |

A small step alone keeps the moves accepted, but the particles then travel too little to find the mode. HMC takes many
small steps per move, so it can do both.

**Question.** Is SMC accepted more often with the HMC setting below than with its default?

**Experiment.** New setting `hmc_particles_512_leapfrog_200_step_0.001`: HMC kernel, 200 leapfrog steps, step size 0.001,
512 particles. The rest stays at the default. This is one named setting but four changed values. Both settings run on
`gaussian_x3_blend`, realisation 1, seeds 100 to 119 (wave 2 used 0 to 49), alternating, one core, PyAutoFit `4a08ecce0`,
committed judge `gaussian_x3@2`, plots off.

**Rule (the card's).** Yes: at least 5 more seeds accepted. No: 1 or fewer more. Otherwise unclear. A failed run counts
as rejected. If the 30 minutes run out first, seeds without both runs are left out and the same rule applies.

**Also reported.** Gradient evaluations, wall time, and ln Z. The protocol judges SMC on its posterior, not on ln Z, but
the pilot's ln Z was 3 to 38 nat too low in runs whose posterior passed.

**Stop.** 20 seeds at each setting, or 30 minutes of running.

**Limits.** The step size was tuned on this problem in the pilot, so the result may not carry to another problem. One
realisation, one machine, shared with other work.

## Result: yes

The HMC setting was accepted on 14 of 15 seeds and the default on 0 of 15. The gain is 14, and the rule asked for 5.
Only 15 of the 20 planned seeds were run. The other five could not have changed the answer: the gain would still be at
least 9.

| | Default | HMC setting |
|---|---:|---:|
| Accepted | 0 of 15 | 14 of 15 |
| Wilson 95 % interval | 0 to 20 % | 70 to 99 % |
| Gradient evaluations, median | 20 thousand | 15.9 million |
| Whole fit, median | 11.5 s | 46.3 s |
| Whole-fit time per accepted answer | none accepted | 49.6 s |

- **The cost is about 775 times more gradient evaluations** but only 4 times the wall time, because this likelihood is
  very cheap. On an expensive likelihood the extra evaluations would dominate.
- **It can still fail badly.** Seed 105 ended with every particle at one wrong point, as the default does.
- **Do not use its ln Z.** Among the 14 accepted runs, SMC's own ln Z runs from 121 to 139 nat; the reference is
  138.9. The protocol does not judge SMC on ln Z. If it did, most of these runs would fail.

**How it ran.** 12:05 to 12:41 UTC, about 15 minutes of running and the rest waiting for another agent's quiet windows.
It was stopped at a seed boundary because the shift was ending, not because of the results. Seed 115 had just started;
its killed row was deleted and the seed is not counted. Wall times are from a busy shared machine with plots off.

**Not covered.** Which of the four changed values matters most. Other realisations or problems. A step size chosen
without a pilot on the same problem. SMC exposes no convergence test, so every row is `not_assessed` for convergence.

Rows, summary and counters: [2026-12-27_smc](../../results/settings_trials/2026-12-27_smc).
