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
