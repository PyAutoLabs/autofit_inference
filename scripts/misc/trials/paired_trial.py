"""Run two settings of one search on the same seeds, alternating, then compare them.

    python scripts/misc/trials/paired_trial.py run nss OLD NEW 100 110 --results-root results/settings_trials/<name>
    python scripts/misc/trials/paired_trial.py report nss OLD NEW 100 120 --results-root results/settings_trials/<name>

``run`` starts one process per fit (``settings_trial.py``) for seeds ``first`` to
``last - 1``. The setting that goes first swaps every seed, so a machine that slows down
slows both. Search plots are switched off: they cost about as much as the sampling and do
not touch it. ``report`` reads the rows back, judges them with the committed
``gaussian_x3@2`` judge and writes ``paired.json`` in the results root. A seed with no row,
or with a failed row, counts as rejected.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path.insert(0, str(_ROOT / "scripts" / "misc"))

from searches import _protocol as protocol  # noqa: E402

DATASET = "gaussian_x3_blend"
CONFIG = "local_jax_cpu_fp64_cache_warm"


def row_path(root: Path, sampler: str, settings: str, seed: int, data_seed: int) -> Path:
    cell = Path(root) / "results" / "searches" / DATASET / f"data_seed{data_seed}" / sampler
    return cell / settings / CONFIG / f"search_seed{seed}.json"


def outcome(gain: int) -> str:
    """The card's rule: at least 5 more accepted seeds is yes, 1 or fewer is no."""
    return "yes" if gain >= 5 else "no" if gain <= 1 else "unclear"


def judge(row: dict | None, offsets: dict | None) -> dict:
    """One attempt: accepted or not, the criteria it failed, its ln Z error and its cost."""
    if row is None:
        return {"accepted": False, "failed": ["no row"]}
    reference = protocol.load_json(
        protocol.reference_file(_ROOT, row["dataset"], row["backend"], row["data_seed"])
    )
    verdict = protocol.verdict(row, reference, offsets)
    log_z = protocol.normalised_log_evidence(
        row.get("log_evidence"), protocol.run_evidence_offset(row, offsets)
    )
    failed = [c["detail"].split()[0] for c in verdict["criteria"] if c["ok"] is False]
    return {
        "accepted": verdict["acceptance"] == "accepted",
        "failed": failed if row["status"] == "complete" else [row["status"].split("\n")[0][:80]],
        "convergence": verdict["convergence"],
        "log_z_error": None if log_z is None else log_z - reference["log_evidence_normalised"],
        "likelihood_evals": row.get("likelihood_evals"),
        "sampling_wall_s": row.get("wall_s"),
        "fit_wall_s": protocol.attempt_wall_s(row),
    }


def summarise(attempts: list[dict]) -> dict:
    def values(key):
        return [a[key] for a in attempts if a.get(key) is not None]

    def median(key):
        return statistics.median(values(key)) if values(key) else None

    accepted, errors = sum(a["accepted"] for a in attempts), values("log_z_error")
    return {
        "accepted": accepted,
        "attempts": len(attempts),
        "wilson_95": protocol.wilson_interval(accepted, len(attempts)),
        "log_z_error_mean": statistics.mean(errors) if errors else None,
        "log_z_error_sd": statistics.stdev(errors) if len(errors) > 1 else None,
        "median_likelihood_evals": median("likelihood_evals"),
        "median_sampling_wall_s": median("sampling_wall_s"),
        "median_fit_wall_s": median("fit_wall_s"),
        "fit_wall_s_per_accepted": sum(values("fit_wall_s")) / accepted if accepted else None,
    }


def report(root: Path, old: tuple, new: tuple, seeds: range, data_seed: int) -> dict:
    """``old`` and ``new`` are ``(sampler, settings)``; the result is keyed ``sampler/settings``."""
    offsets = protocol.load_json(protocol.offsets_file(_ROOT))
    attempts = {
        "/".join(cell): {
            seed: judge(protocol.load_json(row_path(root, *cell, seed, data_seed)), offsets)
            for seed in seeds
        }
        for cell in (old, new)
    }
    old, new = "/".join(old), "/".join(new)
    cells = {name: summarise(list(attempts[name].values())) for name in (old, new)}
    gain = cells[new]["accepted"] - cells[old]["accepted"]
    return {
        "dataset": DATASET,
        "data_seed": data_seed,
        "protocol_id": protocol.PROTOCOL_IDS[2],
        "old": old,
        "new": new,
        "seeds": list(seeds),
        "gain": gain,
        "outcome": outcome(gain),
        "settings": cells,
        "attempts": attempts,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("run", "report"))
    parser.add_argument("sampler")
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int, help="one past the last seed")
    parser.add_argument("--new-sampler", default=None, help="when NEW belongs to another search")
    parser.add_argument("--data-seed", type=int, default=1)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    seeds = range(args.first, args.last)
    old = (args.sampler, args.old)
    new = (args.new_sampler or args.sampler, args.new)
    if args.action == "run":
        env = {**os.environ, "PYAUTO_SKIP_VISUALIZATION": "1"}
        for seed in seeds:
            pair = (old, new) if seed % 2 == 0 else (new, old)
            for cell in pair:
                command = [
                    sys.executable,
                    str(Path(__file__).with_name("settings_trial.py")),
                    *(*cell, str(seed)),
                    *("--data-seed", str(args.data_seed)),
                    *("--results-root", str(args.results_root)),
                ]
                if args.output_dir is not None:
                    command += ["--output-dir", str(args.output_dir)]
                done = subprocess.run(command, env=env, capture_output=True, text=True)
                line = [x for x in done.stdout.splitlines() if "verdict:" in x]
                print(seed, *cell, done.returncode, *line, flush=True)
        return 0
    result = report(args.results_root, old, new, seeds, args.data_seed)
    path = args.results_root / "paired.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("gain", "outcome", "settings")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
