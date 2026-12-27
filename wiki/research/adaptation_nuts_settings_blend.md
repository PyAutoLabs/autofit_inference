# Would other settings make NUTS reliable on the blended three Gaussians?

Suggestion `settings-blackjax-nuts`, Adaptation shift 2026-12-27.

## Plan (committed before the deciding runs)

**What the committed rows say.** All 250 wave-2 rows of `blackjax_nuts` on `gaussian_x3_blend` failed with the same
`TracerBoolConversionError`. None was judged on its samples: no convergence, mode, marginal or evidence test was
reached. A pilot run (seed 900, old setting, PyAutoFit `4a08ecce0`) fails in the same place today.

**Suspected cause.** After sampling, `BlackJAXNUTS.run` recomputes each sample's likelihood with
`_log_likelihood_only`. That function builds the model instance without `ignore_assertions=True`, so the blend's
ordered-centre assertions are tested as Python booleans on traced JAX values. Every setting runs this line.

**Question.** Is there a setting of `af.BlackJAXNUTS` that gets past this error on the blend?

**Experiment.** Seed 100 (wave 2 used 0 to 49), dataset realisation 1, JAX CPU, committed judge `gaussian_x3@2`:

1. the old setting, 200 warm-up steps and 500 samples;
2. a very short run, 20 and 20;
3. a long run, 1000 and 1000, with 4 chains.

**Rule.** If all three fail with this error at this line, no number of seeds can separate two settings: both score 0 of
20 by construction. The card's rule (gains 1 or fewer) then says **no**, and the 40 paired runs are not made. If any
of them completes, the card's paired design runs instead: 20 new seeds, 100 to 119, old and new alternating.

**Stop.** Three runs, or 30 minutes.

**Limits.** This answers the settings question only. Whether NUTS would work with the error repaired is a separate
question with its own plan.

## Result: no

All three settings failed with the same error at the same line (`search.py:673`, called from line 448). The long run had
already taken its 4000 samples when it crashed. So 250 of 250 failures come from a bug in PyAutoFit, not from the
settings. Rows: [2026-12-27_blackjax_nuts](../../results/settings_trials/2026-12-27_blackjax_nuts). One run took 3 to 9 s before it failed, on a busy shared
machine.

## Follow-up plan: does NUTS work once the crash is repaired? (committed before its deciding runs)

**Repair used.** One added argument, `ignore_assertions=True`, in
[nuts_ignore_assertions.patch](../../results/settings_trials/nuts_ignore_assertions.patch). It is applied only in this experiment's copy of PyAutoFit. The search itself
still enforces the ordering through its own objective.

**Pilot (seed 901, not used in the decision).**

- Cold start, 200 warm-up steps and 500 samples: rejected. It never left the start point near the prior medians: its
  residual chi-squared is about 101,600 against 65 for the reference.
- Cold start, 1000 and 1000 with 4 chains: rejected in the same way. More steps do not help.
- Warm start from a short Nautilus run (100 live points), 200 and 500: accepted, in about 105 s including Nautilus.

**Question.** With the repair, is NUTS accepted more often when it starts from a short Nautilus fit?

**Experiment.** Old: cold start. New: warm start, the harness's existing `blackjax_nuts_warm`. Same 200 warm-up steps and
500 samples, seeds 100 to 107, alternating, realisation 1.

**Rule.** Yes: at least 5 more of the 8 seeds accepted. No: 1 or fewer more. Otherwise unclear. A failed run counts as
rejected. This asks for the card's gain of 5 from 8 seeds instead of 20, so it is stricter.

**Stop.** 8 seeds at each setting, or 20 minutes of running.

**Limits.** Nautilus alone already passes 250 of 250 on this problem, so a warm start can show that NUTS works, not
that it is worth using here. The result needs the repair, so it does not change the answer above.
