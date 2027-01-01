"""Run one ``gaussian_x3`` cell at a settings entry that is not on the wave-2 menu.

    python scripts/misc/trials/settings_trial.py nss n_live_800_mcmc_steps_50 100 --results-root results/settings_trials/<name>

The harness runner does all the work, with its committed judge (``gaussian_x3@2``) and
references. This script only adds the named settings to the registry and the wave-2 menu of
its own process, so the committed menu, its manifest and its submits are unchanged. Every row
goes through ``--release-check``: it must be written outside ``results/searches/`` and is
stamped ``release_check: true``, so a scored wave, the catalogue and the summary all skip it.

The dataset is ``gaussian_x3_blend`` unless ``--dataset`` names the other one.
``paired_trial.py`` calls this script for the old and the new setting on the same seeds.
"""

import argparse
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path.insert(0, str(_ROOT / "scripts" / "misc"))

from searches import _wave2 as wave2  # noqa: E402
from searches._runner import SAMPLERS, run_search  # noqa: E402

#: Settings tried here and not in the registry: sampler -> settings name -> constructor kwargs.
TRIAL_SETTINGS = {
    "dynesty_static": {
        # 30 walks is dynesty's own rule (20 + the number of parameters); PyAutoFit passes 5.
        "nlive_200_walks_30": {"nlive": 200, "walks": 30},
        "nlive_200_walks_60": {"nlive": 200, "walks": 60},
        "nlive_400_walks_30": {"nlive": 400, "walks": 30},
        "nlive_200_rslice_13": {"nlive": 200, "sample": "rslice", "slices": 13},
    },
    "nss": {
        "n_live_200_mcmc_steps_200": {"n_live": 200, "num_mcmc_steps": 200},
    },
    "blackjax_nuts": {
        "warmup_1000_samples_1000_chains_4": {
            "num_warmup": 1000,
            "num_samples": 1000,
            "num_chains": 4,
        },
        "warmup_20_samples_20": {"num_warmup": 20, "num_samples": 20},
    },
    "smc": {
        "hmc_particles_512_leapfrog_200_step_0.001": {
            "num_particles": 512,
            "kernel": "hmc",
            "num_integration_steps": 200,
            "step_size": 1.0e-3,
        },
    },
}


#: Wave 2 deferred warm NUTS on the blend because of a crash. A trial may run it.
UNDEFER = {"blackjax_nuts_warm"}


def register(sampler: str, settings_name: str) -> None:
    """Allow ``settings_name`` for ``sampler`` in this process. A committed entry is left as
    it is, so the old setting of a paired trial is the wave-2 one by construction; one which
    is not on the wave-2 menu is only added to this process's copy of the menu."""
    if sampler in UNDEFER:
        wave2.DEFERRED.pop(("gaussian_x3_blend", sampler), None)
    spec = SAMPLERS[sampler]
    if settings_name not in spec.settings:
        spec.settings[settings_name] = TRIAL_SETTINGS[sampler][settings_name]
    if settings_name not in wave2.SETTINGS.get(sampler, (settings_name,)):
        wave2.SETTINGS[sampler] = (*wave2.SETTINGS[sampler], settings_name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sampler", choices=sorted({*TRIAL_SETTINGS, *UNDEFER}))
    parser.add_argument("settings")
    parser.add_argument("seed", type=int)
    parser.add_argument("--dataset", choices=wave2.DATASETS, default="gaussian_x3_blend")
    parser.add_argument("--data-seed", type=int, default=1)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    register(args.sampler, args.settings)
    command = [
        *("--config-name", "local_jax_cpu_fp64", "--cores", "1"),
        *("--wave", "2", "--release-check"),
        *("--settings", args.settings, "--seed", str(args.seed)),
        *("--data-seed", str(args.data_seed), "--results-root", str(args.results_root)),
    ]
    if args.output_dir is not None:
        command += ["--output-dir", str(args.output_dir)]
    return run_search(
        sampler=args.sampler,
        dataset_class=args.dataset,
        model_type="gaussian_x3",
        argv=command,
    )


if __name__ == "__main__":
    raise SystemExit(main())
