# autofit_inference — project state

The Cortex ledger for this repository (`PyAutoCortex/projects.yaml`, row
`autofit_inference`, `ledger: wiki/project/state.md`). Commentary, not the register:
where the ledger and a Cortex ruling disagree, the ruling counts.

## Science goal

Which PyAutoFit non-linear searches — gradient-free and gradient-based — find the right
answer fastest, and how reliably, from a cold start and across seeds, on toy likelihoods
where the truth is known. The first benchmark is `gaussian_x3_blend` +
`gaussian_x3_separated`.

## Now: the `correlated_nd` pilot judged; `correlated_nd@2` frozen (B5c-2a)

**Pulled and judged (B5c-2a, 2026-10-16, autofit_inference#17).** `results/` of RAL 410866
came from the private copy `/mnt/ral/jnightin/inference/autofit_inference_b5c` (per-dataset
tar on the login node; 930 rows; the 8 exact references there are byte-identical to the
committed ones). Every expected run is accounted for
(`results/accounting/correlated_nd_pilot.json` from `scripts/misc/searches/judge_correlated_nd.py`,
reconciled with the committed `sacct` extract `results/accounting/correlated_nd_pilot_sacct.tsv`):
**1040 expected = 749 completed rows + 177 failed + 4 `oom` + 0 missing + 110 deferred**; 930
admitted, 0 refused. Under `correlated_nd@1`: **307 accepted, 623 rejected** (the 4 `oom`
and 177 failed rows are rejected as not completed). The submit had given the four
OUT_OF_MEMORY tasks (263/273/304/383) cap stubs: SLURM's OOM SIGKILL exits 137 under
`timeout`, as the cap's own kill does. `cnd_cap_stub.py --reconcile-oom` rewrote them as `oom`
rows carrying the sacct MaxRSS and wall. `oom` is a new attempt class
(`_correlated_nd.ATTEMPT_CLASSES`), never `failed` or `missing`. The 177 failures:
- 80 Emcee/Zeus rows (d20, banana) crashed in the runner's chain diagnostics after the
  search, which relabelled by `g0.centre`. The harness is fixed and no verdict moves.
- 60 d100 Nautilus rows. At n_live_100, Nautilus needs n_live > D. At n_live_200/400,
  nautilus's HDF5 checkpoint cannot store a D = 100 bound (h5py "object header message is
  too large").
- 10 d100 warm NUTS rows: the provider failed.
- 27 rows stopped at the 4 h cap (d50 Nautilus n_live_100, d50 warm NUTS).

The catalogue's `correlated_nd@1` section is grouped by task and dataset in menu order. It
ranks nothing: the pilot ranks nothing, and nothing is ranked across families.

**Frozen.** `correlated_nd@2` (protocol §11 A2, `_protocol.FROZEN_CND2`) was committed in
**`44c5e77f1fb0`** (`44c5e77f1fb0779f675a8f51247d812183e93b48`) on branch `feature/search-ext-b5c2a-freeze` **before any scored
run existed**. Its values come from `results/calibration/correlated_nd_wave1.json`
(`calibrate_correlated_nd.py`):
- σ-ratio bands per task: evidence [0.85, 1.1] on 79 rows; posterior kept at [0.5, 2.0]
  (1 row, < 20). The ESS and R-hat bars are kept.
- 75 timed cells (`max(600 s, 10 × median pilot attempt wall)`) and 8 probe-first cells
  (Emcee/Zeus on d20 and the banana).
- 21 cells deferred with reasons: the 11 pre-registered cells (110 runs), the cap rule's
  d50 Nautilus n_live_100 ×2 and d50 warm NUTS, and A2's d100 Nautilus ×6 and d100 warm
  NUTS.
- Memory per cell class `max(8 G, ceil(2 × peak))`: d50 Nautilus n_live_400 16 G, d100
  cold NUTS 17 G, every other cell 8 G. An `oom` run is rerun once at twice its request.

Pilot rows stay `@1`; scored rows are `@2` (`protocol_for`, tested). For information only,
with no verdict moving: under the `@2` bands, 34 of the 307 accepted pilot rows would be
rejected, all of them BlackJAX NUTS.

**Next (B5c-2b, `draft/research/autofit_inference/search_ext_b5c2b_scored_wave_submit.md`):**
B5c-2b adds the realisations (data seeds 2–3) and their exact references, the scored-wave
manifest (83 cells × 50 seeds × 3 realisations = 12 450 runs, about 1 430 task-hours at the
pilot medians) and the probe for the 8 probe-first cells. It then submits on RAL
`--partition=ral` from a private pinned copy, with the memory requests above. No scored run
exists yet.

## Decided for the next scored wave: NSS runs with 800 live points

Decided by the human on 2026-12-27. No such wave is written yet, so this is what it must carry:

- **Setting.** NSS runs `n_live_800_mcmc_steps_50` (registered in `scripts/misc/searches/_runner.py`),
  not wave 2's `n_live_200_mcmc_steps_50`. It was accepted on 19 of 20 blend seeds against 13 of 20,
  for 4.6 times the likelihood evaluations
  ([evidence](../research/adaptation_nss_settings_blend.md)). Wave 2's menu and rows stay as they are.
- **Timeout: 1229 s**, until a probe on RAL replaces it. It is the `@2` rule,
  `max(600 s, 10 × the median attempt wall)`, over the probe of 2027-01-01: realisation 1, seeds 0–4,
  both datasets, median 122.9 s, slowest 136.4 s, all 10 runs accepted
  ([rows](../../results/settings_trials/2027-01-01_nss_800_probe)). The probe ran on one core of a
  busy 4-core cloud machine, not on RAL, so its walls are long: sampling took 46 s of the median run.
  A rough estimate for RAL is 90 s a run (its 27 s probe median at 200 live points times the 3.3
  measured between the two settings on a quieter machine), so 1229 s should be enough there.
- **Before the first row.** The wave needs its own protocol version, and its cells are probe-first
  again: five RAL runs at the wave's own PyAutoFit pin, then the rule.
- **`correlated_nd@2` stays at 200.** Decided by the human on 2027-01-02. That wave (B5c-2b) is frozen
  with NSS at 200 live points and not submitted. Its manifest shares wave 2's menu. 800 would need an
  amendment of its protocol and a new pilot of the NSS cells, and was only tested on 10 parameters.

## Before: a second family, `correlated_nd`, pre-registered; its pilot on RAL (B5c)

**Protocol first (B5c, 2026-10-15, autofit_inference#14).** `correlated_nd@1`
(`wiki/project/protocol_correlated_nd.md`) was first committed in **`9ec37795f404`**
(`9ec37795f404200e72f4ffdacce3d89ff694b3d5`) before the generator, the references, the
harness and any `correlated_nd` row, and amended in place by A1 (review round 1, commit
`2d81df8`; completed by the round-2 cap-stub commit) **before any row or submission**. The
family: correlated Gaussians at D = 20, 50, 100 (condition number 10³) and a D = 20 hybrid
Rosenbrock banana, with exact posteriors and ln Z. Eight exact references (4 datasets × 2
backends) are complete and passed the §6 agreement test (backend `Fitness` identity
≤ 6e-14 nat, 200 000 exact draws, truncation, control verdicts accepted).

**Pilot on RAL.** Job **410866** (`submit_correlated_nd_pilot`, array `0-929%100`,
`--partition=ral`, excluding `euclid-ral-compute-[1-4]`, no GPU resources, 2 CPUs / 8 GB,
4 h process cap per run), submitted 2026-10-15 ~23:10 UTC against
the private pin PyAutoFit `df6d218f10cd` / PyAutoNerves `7f3055b7f3d1`: 930 runs (10
seeds × realisation 1 × 93 planned cells), 110 deferred with reasons. It runs from the
**private copy `/mnt/ral/jnightin/inference/autofit_inference_b5c`** (191 delivered files
from `245a3ef`, sha256-verified, plus its own copy of `.pyauto_pin/`), so B5c-2 pulls
`results/` from there. The first submission, **409957**, failed at import in every task
and was cancelled: the shared clone `inference/autofit_inference` had been switched by
another session to an old local `main` (`6114082`; stash "pre-main-switch", 19:24 UTC) and
lost `_autofit_inference_cli.py` and `config/` as the array started. No row was written;
the shared clone is left as found (with this task's delivered, untracked files in it). The
catalogue's `correlated_nd@1` section groups the family by task and dataset, apart from
`gaussian_x3`; nothing is ranked across families.

**Pilot complete (2026-10-16).** `sacct` on 410866: **926 of 930 tasks COMPLETED, 4
OUT_OF_MEMORY** at the 8 G request, all on `corr_gaussian_d50`: task 263 (`nautilus`
`n_live_100`, numpy, seed 3; MaxRSS 7.6 G at 2:42:50), 273 (`nautilus` `n_live_100`,
jax_cpu, seed 3; 7.7 G at 2:42:12), 304 (`nautilus` `n_live_400`, numpy, seed 4; 3.1 G
sampled at 0:52:03) and 383 (`blackjax_nuts_warm` `warmup_200_samples_500`, jax_cpu, seed
3; 8.4 G at 3:51:52). By the human's decision the four are **not rerun in stage 1**; B5c-2
either raises the memory request for those cells or excludes them, with the reason
recorded. The results are **unpulled**: they stay in the private copy
`/mnt/ral/jnightin/inference/autofit_inference_b5c/results/` and are pulled in B5c-2.
**Next (B5c-2):** pull `results/` only, judge under `@1` (check what the 4 OOM tasks left
in `results/`; an OOM kill normally writes no row, so they would count as `missing`), calibrate and freeze
`correlated_nd@2`, then the scored wave.

## Before: scored wave 2 complete and judged under `gaussian_x3@2` (B5b, B5b-2)

**Judged (B5b and B5b-2, 2026-10-15).** All 12,750 pulled wave-2 rows are admitted by
`_wave2.admit`: 11,750 from the scored arrays, the 20-run probe and the 980-run
probe-first remainder (RAL job 409930, pulled in B5b-2). Every row is at the pin
`df6d218f10cd` under `gaussian_x3@2`, none is refused, and every expected run is accounted
for (`results/accounting/gaussian_x3_wave2.json`, `judge_wave2.py`): 13,000 expected =
11,580 rows + 1,170 failed attempts + 0 missing + 250 deferred (blend warm NUTS), with 0
operational kills. **Every leg of the wave is closed** except the deferred blend warm-NUTS leg.

Every one of the 20 references, for 2 datasets × 2 backends × 5 realisations, is
`complete`. Each consists of the Nautilus runs only: on every one the six runs' ln Z
spread (DynestyStatic against Nautilus) is 0.49–7.3 nat, above the §6 0.2 nat (recorded
as a limitation). The JAX blend
realisation-1 reference was rebuilt on the laptop from Nautilus seeds 0 and 2 (pilot) and
seed 1 (RAL).

The `gaussian_x3@2` section of `catalogue/search_catalogue.json` carries each leg's
success rate (Wilson 95 %), attempt count and expected wall per right answer (bootstrap
95 %). Within one task and one dataset it ranks the closed legs that clear the
reliability floor (below) and lists the rest as unreliable. The README's "Scored wave 2"
table renders it, and the journal entries below give the headline.

**Rulings of 2026-10-15 (B5b-2, autofit_inference#12; human-delegated).**

1. *Summary records → `inference-summary@3`.* The ruling named `@2`, but Insight's `@2`
   is already the setups/prepared-problems contract (instance `lens`), so the per-protocol
   split is the next free version, `@3`: `dashboard/summary.json` is an index whose
   `record_shards` name one file per protocol × leg under `dashboard/records/` (101
   shards, the largest 1.6 MB) with its sha256, so no file approaches 50 MB and an
   Insight refresh copies only the shards that changed. The record contract is `@1`'s:
   the 223 pilot records keep their `@1` verdicts in the `gaussian_x3@1` shards.
2. *Catalogue ordering.* Expected wall per right answer stays the primary key, but only
   legs with a success rate ≥ 50 % over ≥ 20 attempts are ranked; the other closed legs
   are listed below as "unreliable" with their numbers, and every row shows its success
   rate and attempts. This is a **post-hoc presentation convention adopted 2026-10-15
   after seeing the wave-2 data** (protocol §8 note, §11 N1), not a pre-registered
   criterion: no verdict changes.

**What stays open.**

- **Insight snapshot.** The `fit` instance moves to `inference-summary@3` in
  PyAutoInsight; its snapshot is refreshed from this repository's `main` after the
  B5b-2 PRs merge (the Insight registry carries `migrating_from: inference-summary@1`
  until then).
- **Pilot rows.** The 223 pilot rows are not re-judged (B5b ruling 1). The 78 JAX blend
  pilot rows stay `not_assessed` with "reference completed after the pilot (B5b)".
- **B5c** (a second model family) was blocked on this task.

## Before: `gaussian_x3@2` frozen; scored wave 2 on RAL (B5a)

**Freeze (B5a, 2026-10-14).** `gaussian_x3@2` (protocol §11 A2, `_protocol.FROZEN_V2`) was
committed in **`72d6faaf1717`** (`72d6faaf17171af1573de0f1d2431dbf4444a947`) on branch `feature/search-ext-b5a-wave2`
(autofit_inference#8) **before any scored run existed**. It freezes the calibration
record's six values (σ-ratio band [0.5, 2.0] and ppc tolerance 10 kept at `@1` on 17 rows;
mode-coverage radius 5.5 px; ESS/R-hat bars kept) and the timeout/censoring rules; the 223
pilot rows stay `@1` with unchanged verdicts. The phase gates are met: A2 (PyAutoFit#1679)
and A4 (PyAutoFit#1685–#1687, merged as `df6d218f1`).

**Scored wave 2.** 50 seeds × realisations 1–5 × every non-deferred leg × both datasets
(13 000 expected runs: 11 750 scored now, 20 probe runs for the 4 probe-first cells whose
other 980 runs follow the probe, 250 deferred — blend warm NUTS), on RAL `--partition=ral`
against a private PyAutoFit pinned at `df6d218f10cd` (PyAutoNerves `7f3055b7f3d1`) under
`/mnt/ral/jnightin/inference/autofit_inference/.pyauto_pin/`, never the shared mirror. References
for the four new realisations per dataset run first. Submission and job ids: `## Runs`.
Pull, catalogue and `@2` verdicts are the next task (B5b).

**Carried to B5b (review of the B5a branch).** (1) The JAX blend reference on realisation 1
can only be built on the laptop (its seeds 0 and 2 are pilot-era runs whose `samples.csv`
is not on RAL): pull Nautilus seed 1, rebuild, and decide explicitly whether the pilot's
`@1` JAX blend rows (today `not_assessed`, reference pending) are re-judged against it —
that is a reassessment (review 06 item 8), not a silent change. Until then the scored
JAX blend realisation-1 rows are written `not_assessed`. (2) The `@2` timeouts are 10× the
laptop pilot medians. The B5a dry run on RAL (job 408236, `euclid-ral-compute-10-1`,
2 CPUs, from a throwaway copy so none of its rows is a wave row) imported the pins and
measured RAL **4–7× faster** than the laptop pilot: DynestyStatic reference leg 122 s
(laptop 518–543 s), DynestyStatic `nlive_200` numpy 28 s (pilot median 173 s),
MultiStartAdam 14 s (102 s), NSS 50-step 26 s. The timeouts are therefore lenient on
RAL, never tighter than the protocol intends — recorded as a limitation of every
censoring decision. It also found `zeus` missing from the shared venv: the pin carries
it in `.pyauto_pin/site` (the shared venv is not modified). (3) The pilot tooling (catalogue,
calibration, `inference-summary@1`) reads wave-1 rows only, so pulling wave-2 rows never
moves the pilot outputs.

## Before: wave-1 pilot stopped at 223 of 520 runs (B3); the rest is wave 2 on RAL

B3 (2026-10-08) ran the wave-1 pilot of `gaussian_x3@1` on one shared laptop and was
stopped by the wrap-up ruling with **223 of 520** expected runs on disk
(`results/searches/`, every row flagged `pilot`). The pilot **ranks nothing**; it
calibrates the protocol. Every run without a row is `deferred` with its reason in
`catalogue/search_catalogue.json` and `dashboard/summary.json`: wave 2 on RAL
`--partition=ral`, NSS to phase A3b. The pilot ran on PyAutoFit main `0dbf258c4f5e`,
**before phase A2** (PyAutoFit#1679, gradients under JAX): the BFGS/LBFGS non-finite
results are expected to change once A2 merges and are not a judgement on those searches.
References: numpy blend and both separated references are complete; the JAX blend
reference is pending at 2 of 3 Nautilus runs (seed 1 deferred), so JAX blend rows are
`not_assessed`. The calibration record (`results/calibration/gaussian_x3_wave1.json`)
keeps the σ-ratio band and ppc tolerance at `@1` (17 calibration rows < 20).

**Freeze gate (protocol §7, 2026-10-14).** `gaussian_x3@2` is frozen from that existing
calibration **before any scored run**; the pilot is not restarted, and its 297 deferred
runs become scored wave-2 runs, never calibration input. The freeze proceeds on **17
calibration rows against the 20-row target**. That is acceptable because the
pre-declared < 20 rule already keeps the σ-ratio band and ppc tolerance at `@1`, so
`@2` loosens nothing on thin evidence; and the 3 missing rows cannot come from the pilot
output on disk (every completed nested row with a complete reference is already counted,
JAX blend nested rows wait on the pending JAX blend reference, and the only row-less run
directories are two interrupted non-nested runs). Scored wave 2 still waits for a
PyAutoFit revision after phases A2 **and** A4.

Born 2026-10-07 as phase B1 of the `search-extensibility` epic (PyAutoMind#492; ledger
`PyAutoMind/draft/research/autofit/search_extensibility_epic.md`). The repo has a lint-green
skeleton, is registered in the Mind, Heart and Cortex (`status: planned`), and has a clone
on RAL. B2 brought the harness and datasets; B3's pilot flips the Cortex row to
`active` and starts the `fit` instance in PyAutoInsight (`inference-summary@1`).

## Runs

**`correlated_nd` pilot (B5c), submitted 2026-10-15 ~22:40 UTC** on RAL `--partition=ral`:

| job | array (throttle) | what |
|---|---|---|
| 409957 | 0-929 (%100) | first submission from the shared clone: failed at import (clone disturbed), cancelled, no rows |
| 410866 | 0-929 (%100) | `correlated_nd@1` pilot from the private copy `inference/autofit_inference_b5c`: 930 runs, one per task, 4 h process cap; protocol §7. Finished 2026-10-16: 926 COMPLETED, 4 OUT_OF_MEMORY at 8 G (tasks 263, 273, 304, 383); results unpulled |

Login-node dry run first: pins at their commits and imported, TSV lines and leaves resolve,
a numpy LBFGS row on `corr_gaussian_d20` was written at the pin under `correlated_nd@1`
(stopped by the dry run's 900 s `timeout` on the slow login node, so its `Terminated` row
also exercised the SIGTERM path), and `sbatch --test-only` accepted the script.

**Scored wave 2, submitted 2026-10-14 17:19 BST** on RAL `--partition=ral` (excluding the
four 252-CPU nodes), 2 CPUs and 6 GB per task, from branch `feature/search-ext-b5a-wave2`
at `f0b3eef`, against the private pin PyAutoFit `df6d218f10cd` / PyAutoNerves
`7f3055b7f3d1` (+ `zeus` 2.5.4 in `.pyauto_pin/site`). `squeue` at submission: other
campaigns held `ral` with three 252-CPU `euclid` Pilot__Xlarge jobs (408225, 408226,
408230) and one 236-CPU `mlam` job (408241); 1196 of 2188 `ral` CPUs idle; no pending GPU
jobs. Nothing is pulled or scored in B5a.

| job | array (throttle) | what | depends on |
|---|---|---|---|
| 408244 | 0-49 (%50) | blend references: realisations 2–5 × both backends × Nautilus/DynestyStatic seeds 0–2, + JAX Nautilus seed 1 on realisation 1, + NSS `ln 3!` | — |
| 408245 | 0-47 (%48) | separated references: realisations 1, 3, 4, 5 × both backends × 6 runs | — |
| 408246 | 0-19 (%20) | probe: Zeus JAX and NSS 50-step, both datasets, realisation 1, seeds 0–4 | — |
| 408346 | 0-7 (%8) | blend reference builds (MAP + `build_reference.py`) | afterany 408244 |
| 408347 | 0-7 (%8) | separated reference builds | afterany 408245 |
| 408348 | 0-379 (%60) | scored blend numpy, 2250 runs | afterany 408346, 408347 |
| 408365 | 0-344 (%60) | scored blend jax_cpu, 3500 runs | afterany 408346, 408347 |
| 408366 | 0-379 (%60) | scored separated numpy, 2250 runs | afterany 408346, 408347 |
| 408367 | 0-389 (%60) | scored separated jax_cpu, 3750 runs | afterany 408346, 408347 |

Dry run (not part of the wave): 408236. Peak footprint 240 scored tasks = 480 CPUs.

**All nine finished and were pulled in B5b (2026-10-15).** sacct: all 1,629 array tasks
`COMPLETED`, exit 0. The table gives each job's wall from its first start to its last end:

| job | wall | pulled |
|---|---|---|
| 408244 | 1:04 | rows in `results/reference/gaussian_x3_blend/` |
| 408245 | 0:26 | rows in `results/reference/gaussian_x3_separated/` |
| 408246 | 0:03 | 20 probe rows |
| 408346 | 0:01 | reference builds |
| 408347 | 0:01 | reference builds |
| 408348 | 1:53 | 2250 rows |
| 408365 | 1:46 | 3500 rows |
| 408366 | 1:51 | 2250 rows |
| 408367 | 1:57 | 3750 rows |

The pull was `results/` only, as a parallel per-directory tar on the login node: rsync
ran at ~0.16 files/s over the RAL NFS. `output/` was not pulled, because of laptop disk;
only the one run directory the JAX blend reference needs came back.

**Probe-first remainder, submitted 2026-10-15 (B5b):**

| job | array (throttle) | what |
|---|---|---|
| 409930 | 0-19 (%20) | `submit_wave2_remainder`: Zeus JAX + NSS 50-step, both datasets, the 980 runs after the probe, each under its probe-derived `@2` timeout; `--partition=ral`, same `--exclude` and pin guards as B5a |

The submit and its table were generated by `plan_wave2.py` and copied by `scp` into the
RAL clone, which stays at `f0b3eef`. Its runner, protocol values and pin are unchanged by
B5b; the sha256 of both files matches the branch.

**Finished and pulled in B5b-2 (2026-10-15).** sacct: all 20 array tasks `COMPLETED`,
started 16:08 and ended 17:38 UTC (wall 1:30 from first start to last end; NSS tasks
0:17–0:19, Zeus tasks 1:21–1:30). Pulled `results/` only, as a 12-way parallel
per-directory tar of the 20 row directories on the login node (1.9 MB compressed): 1,000
rows, the 980 remainder rows plus the 20 probe rows, which were byte-identical to the
committed ones. `output/` and the SLURM logs stay on RAL.

Wave-1 pilot rows (223, `pilot: true`) are under `results/searches/`; reference runs are
under `results/reference/`. Per-cell counts: README "Search rows" and the catalogue.

## Journal

Copy `_template.md` to the bottom of this section, newest last.

### 2026-10-08 — wave-1 pilot, stopped at 223 of 520 runs

**What ran.** Local CPU (one shared WSL laptop, no RAL job ids), `local_numpy_fp64` and
`local_jax_cpu_fp64` (warm cache), both datasets, search seeds 0–9 where reached, on
PyAutoFit main `0dbf258c4f5e` (pre-A2). 223 rows: point/MAP 160 (every planned seed),
evidence 40, posterior 23; one BlackJAXNUTS row is a failed trace
(`TracerBoolConversionError` on the asserted blend). Also the JAX blend Nautilus
`n_live=2000` reference seeds 0 and 2. Stopped by the B3 wrap-up ruling; 297 runs
deferred (wave 2 on RAL `--partition=ral`; NSS to A3b).

**What we learned.** Pilot only — nothing is ranked. Accepted / attempted under `@1`:
separated evidence 15/20, separated point/MAP 10/80, separated posterior 3/11, blend
evidence 7/20 (10 not assessed: JAX blend reference pending), blend point/MAP 0/80 (60
not assessed), blend posterior 0/12 (8 not assessed). BFGS/LBFGS non-finite results
precede A2 and are expected to change. Calibration: 17 nested calibration rows (< 20),
so the σ-ratio band and ppc tolerance stay at `@1`.

**Next.** Freeze `gaussian_x3@2` from the existing 17-row calibration (protocol §7)
before any scored run; do not restart the pilot. Then, on a PyAutoFit revision frozen
after phases A2 and A4, run scored wave 2 (which absorbs the deferred cells) and the JAX
blend reference seed 1 on RAL `--partition=ral` (phase B5).

### 2026-10-15 — scored wave 2 judged under `gaussian_x3@2` (B5b)

**What ran.** RAL `--partition=ral`, jobs 408244–408367 (B5a), against the private
PyAutoFit pin `df6d218f10cd`. 11,770 rows came back: 50 seeds × 5 realisations per leg,
both datasets, plus the 20-run probe. Every row is admitted and every expected run is
accounted for (`results/accounting/gaussian_x3_wave2.json`). Failed attempts are part of
the success rates below:

- 920 non-finite results on the blend: BFGS 250 + 250 and LBFGS 210 + 210, numpy + JAX;
- 250 `TracerBoolConversionError` (cold NUTS on the asserted blend).

The 980 probe-first remainder runs are job 409930.

**What we learned.** These are the `@2` verdicts for the closed legs. They are compared
only within one task and one dataset (`catalogue/search_catalogue.json`, `gaussian_x3@2`);
"wall" is the expected wall per right answer on RAL.

- **Evidence.**
  - Nautilus is accepted on 250/250 at every `n_live` on both datasets and both backends,
    for 250–520 s per right answer.
  - DynestyStatic is accepted on 36/250 (blend) and 103/250 (separated), and
    DynestyDynamic on 59/250 and 145/250. Their failures are mostly §4(c): ln Z misses
    the Nautilus-only reference by more than 1 nat, matching the DynestyStatic–Nautilus
    disagreement inside every reference.
  - Because DynestyStatic is cheap, its wall per right answer (62–190 s) is the lowest
    despite the low success rate. Read the success
    rate beside it. That sort key is the catalogue's, not a §8 rule; the README marks legs
    whose bootstrap intervals overlap as tied.
- **Point/MAP.**
  - MultiStartProdigy is the only search that succeeds: 152/250 on the blend (18 s per
    right answer) and 250/250 on the separated control (9 s).
  - BFGS, LBFGS, MultiStartAdam, MultiStartADABelief and MultiStartLion are 0/250 on both
    datasets. On the blend, BFGS and LBFGS are mostly non-finite; elsewhere they stop at
    local optima far below the reference MAP.
  - LBFGS returning +inf on blend numpy at the pin is recorded as an outcome (carried
    decision c), not fixed.
- **Posterior.**
  - Warm BlackJAXNUTS on the separated control is 250/250 (237 s).
  - Zeus numpy on the separated control is 198/250 (216 s).
  - Emcee, cold NUTS, SMC, and Zeus numpy on the blend are 0/250. Emcee does not mix in
    2000 steps (its medians sit many σ from the reference), and cold NUTS fails at trace
    time on the blend. On the separated control, cold NUTS and SMC complete but fail the
    §4(b) posterior checks (medians, σ ratio, ppc) on all 250; so does Emcee (498 of 500
    on (b)1).
- **numpy vs JAX.** The two backends gave identical acceptance counts for every Dynesty
  and Nautilus leg (same seeds, data and algorithm). Only the walls differ.

Two limitations bear on these numbers:

1. **Lenient timeouts.** The pilot-derived timeouts are lenient on RAL (10× laptop
   medians; RAL is 4–7× faster). No scored attempt hit its timeout.
2. **Pilot not re-judged.** The pilot is not re-judged: its 78 JAX blend rows stay
   `not_assessed` ("reference completed after the pilot (B5b)").

**Next.**

1. **B5b-2.** Pull job 409930 and judge the Zeus JAX and NSS cells under their probe
   timeouts, closing the wave.
2. **Summary form.** The human chooses the form for the wave-2 summary records
   (autofit_inference#10).

### 2026-10-15 — probe-first remainder judged; wave 2 closed (B5b-2)

**What ran.** RAL job 409930 (`submit_wave2_remainder`, `--partition=ral`, private pin
`df6d218f10cd`): the 980 runs of the four probe-first cells after their probe, Zeus on JAX
and NSS `n_live_200_mcmc_steps_50`, both datasets, realisations 1–5 × 50 seeds, each under
its probe-derived `@2` timeout (NSS 600 s, Zeus 1168 s). Every run completed; none came
near its timeout (NSS ≤ 29 s, Zeus ≤ 131 s), so nothing was censored.

**What we learned.** These are the `@2` verdicts. They are compared only within one task
and one dataset. "Wall" is the expected wall per right answer on RAL, and the ranking
uses the reliability floor of ruling 2.

- **Evidence.** NSS (50 slice steps, JAX) is accepted on 158/250 runs on the blend (63 %,
  33 s per right answer) and 210/250 on the separated control (84 %, 24 s). It leads both
  evidence rankings, ahead of Nautilus (100 %, 250–520 s). Almost every NSS failure is
  §4(c): ln Z misses the Nautilus-only reference by more than 1 nat (90 of 92 on the
  blend, 40 of 40 on the control). Under the floor, DynestyStatic (14 % blend, 41 %
  control) and blend DynestyDynamic (24 %) are listed as unreliable. Separated
  DynestyDynamic (58 %) is ranked, behind NSS.
- **Posterior.** Zeus on JAX is 0/250 on the blend (236 fail §4(b)1, the medians) and
  190/250 on the separated control (76 %, 136 s). That makes it first among the
  separated posterior legs, ahead of Zeus numpy (79 %, 216 s) and warm BlackJAXNUTS
  (100 %, 237 s), whose bootstrap interval overlaps Zeus numpy's. The blend posterior
  task has no reliable leg.
- **Point/MAP** is unchanged: MultiStartProdigy is the only ranked leg on either dataset.

**Next.**

1. **Insight.** After the B5b-2 PRs merge, refresh the Insight `fit` snapshot from `main`
   under `inference-summary@3` and run `pyauto-insight check` online.
2. **B5c.** A second model family (`search_ext_b5c_second_model_family.md`).
