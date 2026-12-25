# Paired review: af.NSS ln Z at PyAutoFit 2026.12.20.1 against wave 2, seed by seed

Card: PyAutoInsight `tasks/nss_release_paired_review.md` (campaign `nss-release-pairing`).
Dataset `gaussian_x3_blend` data seed 1, settings `n_live_200_mcmc_steps_50`, search seeds 0-20.
Read from the committed rows at `d42a780cf3a0274ccd57eabb143bdf383d5495c9`. No search was run.

- Wave 2: `results/searches/gaussian_x3_blend/data_seed1/nss/n_live_200_mcmc_steps_50/ral_jax_cpu_fp64_cache_warm`
- Release check: `results/release_checks/pyautofit_2026.12.20.1/results/searches/gaussian_x3_blend/data_seed1/nss/n_live_200_mcmc_steps_50/local_jax_cpu_fp64_cache_warm`

**21 of 21 pairs agree within 0.01 nat.** The largest difference is 2.9e-12 nat.
Each pair also used exactly the same number of likelihood evaluations.
Wave-2 ln Z scatters by 1.23 nat between these seeds, so the agreement is not chance.

| | Wave 2 | Release check |
|---|---|---|
| PyAutoFit | `df6d218f10cd` | `6bbd287fd527` (2026.12.20.1) |
| JAX | 0.10.2 | 0.12.0.1 |
| Machine | RAL, 1 core | laptop, 12 cores |

ln Z is the row's `log_evidence`, without the `ln 3!` offset.

| seed | ln Z, wave 2 | ln Z, release check | difference | evaluations, wave 2 | evaluations, release check |
|---:|---:|---:|---:|---:|---:|
| 0 | 135.3540826368 | 135.3540826368 | +1.2e-12 | 2166051 | 2166051 |
| 1 | 137.6233961683 | 137.6233961683 | +4.3e-13 | 2042608 | 2042608 |
| 2 | 135.6710171650 | 135.6710171650 | -1.7e-12 | 2248554 | 2248554 |
| 3 | 137.0691880103 | 137.0691880103 | -1.1e-12 | 2038344 | 2038344 |
| 4 | 137.0839084163 | 137.0839084163 | +8.2e-13 | 2056191 | 2056191 |
| 5 | 135.2188281128 | 135.2188281128 | +5.4e-13 | 2185338 | 2185338 |
| 6 | 136.4598845776 | 136.4598845776 | +2.3e-12 | 2091341 | 2091341 |
| 7 | 139.3966938308 | 139.3966938308 | +3.4e-13 | 1981647 | 1981647 |
| 8 | 136.3747301993 | 136.3747301993 | +8.0e-13 | 2131982 | 2131982 |
| 9 | 138.4369409471 | 138.4369409471 | +9.1e-13 | 2036792 | 2036792 |
| 10 | 136.5783101516 | 136.5783101516 | +5.1e-13 | 2038710 | 2038710 |
| 11 | 137.0773975364 | 137.0773975364 | +0.0e+00 | 2122175 | 2122175 |
| 12 | 138.3251067360 | 138.3251067360 | +4.3e-13 | 1977879 | 1977879 |
| 13 | 138.1504990320 | 138.1504990320 | -8.8e-13 | 2056478 | 2056478 |
| 14 | 136.8510678448 | 136.8510678448 | +1.3e-12 | 2150394 | 2150394 |
| 15 | 136.8735596422 | 136.8735596422 | -7.7e-13 | 2169615 | 2169615 |
| 16 | 134.2963245732 | 134.2963245732 | +7.1e-13 | 2229329 | 2229329 |
| 17 | 137.5954319554 | 137.5954319554 | +2.9e-12 | 2097347 | 2097347 |
| 18 | 136.6721486125 | 136.6721486125 | -1.3e-12 | 2118838 | 2118838 |
| 19 | 137.4621692319 | 137.4621692319 | +4.5e-13 | 2057446 | 2057446 |
| 20 | 138.5239989817 | 138.5239989817 | -2.6e-13 | 2058585 | 2058585 |

This covers one search, one setting and one dataset. It says nothing about speed or other searches.
The card's frozen protocol turns the count into a proposed verdict after the merge; this table records none.
