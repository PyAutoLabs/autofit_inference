"""Try a sampler PyAutoFit cannot run on ``gaussian_x3_blend``, judged by ``gaussian_x3@2``.

    python scripts/misc/trials/standalone_blend.py check
    python scripts/misc/trials/standalone_blend.py offset ultranest --results-root results/sampler_trials/<name>
    python scripts/misc/trials/standalone_blend.py run ultranest 200 --results-root results/sampler_trials/<name>
    python scripts/misc/trials/standalone_blend.py report ultranest --results-root results/sampler_trials/<name>

``--settings`` picks a named entry of ``SETTINGS``. Each one needs its own ``offset``.

The model, priors and likelihood are written again here in plain numpy so that the script
needs no PyAuto library; ``check`` compares them with the committed MAP reference and
checks the reference ln Z by importance sampling around that MAP. The ordered-centre
assertions are applied as the numpy back end does it: a point that breaks them gets a very
low likelihood. ``offset`` measures how the sampler counts that excluded volume, by the
recipe of ``scripts/misc/reference/run_constant_likelihood.py``.

Rows are stamped ``release_check: true`` and written outside ``results/searches/``, so no
scored wave, catalogue or summary reads them.
"""

import argparse
import datetime
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path.insert(0, str(_ROOT / "scripts" / "misc"))

from searches import _posterior as post  # noqa: E402
from searches import _protocol as protocol  # noqa: E402
from trials import standalone_sampler as known  # noqa: E402

DATASET = "gaussian_x3_blend"
DATA_SEED = 1
SEEDS = tuple(range(200, 210))
#: The rule of a card that does not use the 10 seeds above: its seeds, the accepted seeds a
#: yes needs, and the rejected seeds that make a no.
CARD_RULES = {("ultranest", "slice_20"): {"seeds": tuple(range(200, 206)), "yes": 6, "no": 3}}
PPC_DRAWS = 500
#: The likelihood of a point that breaks the centre order. pocoMC documents ``-inf`` for a
#: forbidden point; UltraNest refuses it, so it gets PyAutoFit's own very low number.
FORBIDDEN = {"ultranest": -1.0e99, "pocomc": -math.inf}
#: The near-constant likelihood of the offset check (``models/gaussian_x3.py``).
TIE_BREAK = 1.0e-3

KEYS = tuple(f"g{i}.{p}" for i in range(3) for p in ("centre", "normalization", "sigma")) + (
    "background.level",
)
CENTRES, NORMS, SIGMAS = [0, 3, 6], [1, 4, 7], [2, 5, 8]
#: Lower and upper prior limits; the normalizations are uniform in their logarithm.
LOWER = np.array([0.0, 1.0e-2, 0.5] * 3 + [-1.0])
UPPER = np.array([100.0, 1.0e2, 30.0] * 3 + [1.0])
LOG_UNIFORM = np.array([False, True, False] * 3 + [False])


def to_flat(theta):
    """Parameters to the coordinates in which the prior is flat."""
    return np.where(LOG_UNIFORM, np.log(np.where(LOG_UNIFORM, theta, 1.0)), theta)


def from_flat(flat):
    return np.where(LOG_UNIFORM, np.exp(np.where(LOG_UNIFORM, flat, 0.0)), flat)


FLAT_LOWER, FLAT_UPPER = to_flat(LOWER), to_flat(UPPER)


class Blend:
    """The committed realisation. ``ordered`` applies the centre assertions; ``constant``
    swaps the likelihood for the near-constant one of the offset check."""

    dimension = len(KEYS)

    def __init__(self, forbidden: float, ordered: bool = True, constant: bool = False):
        folder = _ROOT / "dataset" / DATASET
        self.data = np.asarray(json.loads((folder / "data.json").read_text()), dtype=float)
        self.noise = np.asarray(json.loads((folder / "noise_map.json").read_text()), dtype=float)
        self.x = np.arange(len(self.data), dtype=float)
        self.forbidden, self.ordered, self.constant = forbidden, ordered, constant
        self.evaluations = 0

    def curves(self, theta):
        theta = np.atleast_2d(theta)
        total = np.repeat(theta[:, 9:], len(self.x), axis=1)
        for c, n, s in zip(CENTRES, NORMS, SIGMAS):
            z = (self.x - theta[:, [c]]) / theta[:, [s]]
            total += theta[:, [n]] / (theta[:, [s]] * math.sqrt(2 * math.pi)) * np.exp(-0.5 * z * z)
        return total

    def allowed(self, theta):
        centres = np.atleast_2d(theta)[:, CENTRES]
        return (centres[:, 0] < centres[:, 1]) & (centres[:, 1] < centres[:, 2])

    def log_likelihood(self, theta):
        theta = np.atleast_2d(theta)
        self.evaluations += len(theta)
        if self.constant:
            values = -TIE_BREAK * theta[:, 9] ** 2
        else:
            residual = (self.data - self.curves(theta)) / self.noise
            normalisation = np.sum(np.log(2 * np.pi * self.noise**2))
            values = -0.5 * (np.sum(residual**2, axis=1) + normalisation)
        return np.where(self.allowed(theta), values, self.forbidden) if self.ordered else values


def run_ultranest(
    target: Blend, seed: int, slice_steps: int = 0, walkers: int = 1, **settings
) -> dict:
    """``slice_steps`` above 0 replaces region sampling by UltraNest's slice step sampler, with
    that many steps per new point and the direction its documentation recommends. More than one
    walker selects its vectorised form, which moves that many points in one likelihood call."""
    import ultranest
    from ultranest import popstepsampler, stepsampler

    np.random.seed(seed)
    sampler = ultranest.ReactiveNestedSampler(
        list(KEYS),
        target.log_likelihood,
        lambda cube: from_flat(FLAT_LOWER + cube * (FLAT_UPPER - FLAT_LOWER)),
        vectorized=True,
    )
    if slice_steps and walkers > 1:
        sampler.stepsampler = popstepsampler.PopulationSliceSampler(
            popsize=walkers,
            nsteps=slice_steps,
            generate_direction=popstepsampler.generate_mixture_random_direction,
        )
    elif slice_steps:
        sampler.stepsampler = stepsampler.SliceSampler(
            nsteps=slice_steps,
            generate_direction=stepsampler.generate_mixture_random_direction,
        )
    result = sampler.run(show_status=False, viz_callback=False, **settings)
    weighted = result["weighted_samples"]
    # The package's own check that the walks were long enough: it asks for more than half.
    walks = {}
    if slice_steps:
        fraction = float(sampler.stepsampler.far_enough_fraction)  # NaN if it took no step
        walks["far_enough"] = fraction if math.isfinite(fraction) else None
    return {
        **walks,
        "log_evidence": float(result["logz"]),
        "log_evidence_error": float(result["logzerr"]),
        "evaluations_reported": int(result["ncall"]),
        "insertion_order_converged": bool(result["insertion_order_MWW_test"]["converged"]),
        "matrix": np.asarray(weighted["points"]),
        "weights": np.asarray(weighted["weights"]),
        "log_likelihood": np.asarray(weighted["logl"]),
    }


def run_pocomc(target: Blend, seed: int, **settings) -> dict:
    import pocomc
    from scipy.stats import loguniform, uniform

    prior = pocomc.Prior(
        [
            loguniform(lo, hi) if log else uniform(lo, hi - lo)
            for lo, hi, log in zip(LOWER, UPPER, LOG_UNIFORM)
        ]
    )
    sampler = pocomc.Sampler(
        prior, target.log_likelihood, vectorize=True, random_state=seed, **settings
    )
    sampler.run(progress=False)
    samples, weights, log_l, _ = sampler.posterior()
    log_z, error = sampler.evidence()
    return {
        "log_evidence": float(log_z),
        "log_evidence_error": float(error),
        "evaluations_reported": int(sampler.calls),
        "matrix": np.asarray(samples),
        "weights": np.asarray(weights),
        "log_likelihood": np.asarray(log_l),
    }


RUNNERS = {"ultranest": run_ultranest, "pocomc": run_pocomc}

#: Named settings. ``default`` is the package's own, unchanged.
SETTINGS = {
    "ultranest": {
        "default": {},
        # 2, 4 and 8 steps per parameter.
        **{f"slice_{n}": {"slice_steps": n} for n in (20, 40, 80)},
        **{f"slice_{n}_walkers_100": {"slice_steps": n, "walkers": 100} for n in (20, 40, 80)},
    },
    "pocomc": {"default": {}},
}


def summary_statistics(target: Blend, matrix, weights, log_l, seed: int) -> dict:
    """The statistics the judge reads, by the runner's own code (``_runner.run_search``)."""
    log_prior = -np.sum(np.log(matrix[:, NORMS]), axis=1)
    out = post.summarise_samples(matrix, weights, KEYS, log_l, log_l + log_prior)
    draws = post.relabel_matrix(post.equal_weight_draws(matrix, weights, PPC_DRAWS, seed), KEYS)
    curve = np.median(target.curves(draws), axis=0)
    out["ppc_chi2"] = float(np.sum(((target.data - curve) / target.noise) ** 2))
    return out


def now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def row_path(root: Path, sampler: str, settings: str, seed: int) -> Path:
    return Path(root) / sampler / settings / f"seed{seed}.json"


def offset_path(root: Path, sampler: str, settings: str = "default") -> Path:
    folder = Path(root) / sampler
    return (folder if settings == "default" else folder / settings) / "offset.json"


def run(sampler: str, settings: str, seed: int, root: Path) -> int:
    path = row_path(root, sampler, settings, seed)
    if path.exists():
        raise SystemExit(f"{path} exists: a seed is run once")
    target = Blend(FORBIDDEN[sampler])
    row = {
        "trial": True,
        "release_check": True,  # the stamp every scored reader already skips
        "schema_version": 1,
        "protocol_id": protocol.PROTOCOL_IDS[2],
        "wave": 2,
        "sampler": sampler,
        "family": "nested" if sampler == "ultranest" else "smc",
        "task": "evidence",
        "model": "gaussian_x3",
        "dataset": DATASET,
        "data_seed": DATA_SEED,
        "backend": "numpy",
        "assertion_mechanism": "raise_resample",
        "settings_name": settings,
        "settings": SETTINGS[sampler][settings],
        "seed": seed,
        "versions": known.versions(),
        "started": now(),
    }
    start = time.perf_counter()
    try:
        result = RUNNERS[sampler](target, seed, **SETTINGS[sampler][settings])
        parts = [result.pop(k) for k in ("matrix", "weights", "log_likelihood")]
        row.update(result)
        row["likelihood_evals"] = target.evaluations
        row.update(summary_statistics(target, *parts, seed))
        row["status"] = "complete" if math.isfinite(row["log_evidence"]) else "failed: no ln Z"
    except Exception as error:  # a crash is a result here: it counts as rejected
        row["status"] = f"failed: {type(error).__name__}: {error}"
        row["likelihood_evals"] = target.evaluations
    row["completed"] = row["status"] == "complete"
    row["wall_s_shared_machine"] = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2) + "\n")
    print(sampler, settings, seed, row["status"], row.get("log_evidence"), row["likelihood_evals"])
    return 0


def measure_offset(sampler: str, settings: str, root: Path, seed: int = 0) -> int:
    """ln Z of the near-constant likelihood with and without the centre order."""
    runs = {}
    for label, ordered in (("assert", True), ("exch", False)):
        target = Blend(FORBIDDEN[sampler], ordered=ordered, constant=True)
        result = RUNNERS[sampler](target, seed, **SETTINGS[sampler][settings])
        runs[label] = {k: v for k, v in result.items() if isinstance(v, (int, float, bool))}
    difference = runs["assert"]["log_evidence"] - runs["exch"]["log_evidence"]
    window = protocol.THRESHOLDS["offset_window_nat"]
    match = [o for o in (0.0, -protocol.LN_3_FACTORIAL) if abs(difference - o) <= window]
    record = {
        "offset": match[0] if match else None,
        "validated": bool(match),
        "settings_name": settings,
        "difference": difference,
        "seed": seed,
        "runs": runs,
        "versions": known.versions(),
    }
    path = offset_path(root, sampler, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(sampler, json.dumps(record))
    return 0


def judge(row: dict | None, offset: dict) -> dict:
    """One attempt against the committed judge and reference."""
    if row is None:
        return {"accepted": False, "verdict": "open", "failed": ["no row"]}
    reference = protocol.load_json(
        protocol.reference_file(_ROOT, DATASET, row["backend"], row["data_seed"])
    )
    offsets = {"offsets": {row["sampler"]: {row["backend"]: offset}}}
    verdict = protocol.verdict(row, reference, offsets)
    log_z = protocol.normalised_log_evidence(row.get("log_evidence"), offset["offset"])
    return {
        "accepted": verdict["acceptance"] == "accepted",
        "verdict": verdict["acceptance"],
        "failed": [c["detail"] for c in verdict["criteria"] if c["ok"] is not True]
        if row["status"] == "complete"
        else [row["status"]],
        "log_z_error": None if log_z is None else log_z - reference["log_evidence_normalised"],
        "log_z_error_reported": row.get("log_evidence_error"),
        "ess_kish": row.get("ess_kish"),
        "likelihood_evals": row["likelihood_evals"],
    }


def outcome(accepted: int, rejected: int, yes: int = 9, no: int = 5) -> str:
    """The card's rule, by default for 10 seeds. Some of them may still be open."""
    return "yes" if accepted >= yes else "no" if rejected >= no else "unclear"


def report(sampler: str, settings: str, root: Path) -> dict:
    rule = CARD_RULES.get((sampler, settings), {"seeds": SEEDS, "yes": 9, "no": 5})
    seeds = rule["seeds"]
    unmeasured = {"offset": None, "validated": False}  # then ln Z is not judged
    offset = protocol.load_json(offset_path(root, sampler, settings)) or unmeasured
    attempts = {
        seed: judge(protocol.load_json(row_path(root, sampler, settings, seed)), offset)
        for seed in seeds
    }
    accepted = sum(a["accepted"] for a in attempts.values())
    rejected = sum(a["verdict"] == "rejected" for a in attempts.values())
    errors = [a["log_z_error"] for a in attempts.values() if a.get("log_z_error") is not None]
    evaluations = [a["likelihood_evals"] for a in attempts.values() if "likelihood_evals" in a]
    return {
        "sampler": sampler,
        "settings": settings,
        "dataset": DATASET,
        "data_seed": DATA_SEED,
        "protocol_id": protocol.PROTOCOL_IDS[2],
        "offset": offset["offset"],
        "seeds": list(seeds),
        "accepted": accepted,
        "rejected": rejected,
        # Seeds that are open or not judged leave the outcome unclear.
        "outcome": outcome(accepted, rejected, rule["yes"], rule["no"]),
        "wilson_95": protocol.wilson_interval(accepted, accepted + rejected),
        "log_z_error_mean": statistics.mean(errors) if errors else None,
        "log_z_error_sd": statistics.stdev(errors) if len(errors) > 1 else None,
        "log_z_error_largest": max(map(abs, errors)) if errors else None,
        "likelihood_evals_median": statistics.median(evaluations) if evaluations else None,
        "likelihood_evals_per_accepted": sum(evaluations) / accepted if accepted else None,
        "attempts": attempts,
    }


def check(draws: int = 400_000, seed: int = 0) -> dict:
    """The numpy model against the committed MAP, and the reference ln Z by a second route:
    importance sampling from a wide multivariate t around the MAP, in flat-prior
    coordinates. It assumes the single peak the reference reports."""
    reference = protocol.load_json(protocol.reference_file(_ROOT, DATASET, "numpy", DATA_SEED))
    target = Blend(-math.inf)
    vector = np.asarray(reference["map"]["vector"])
    difference = float(target.log_likelihood(vector)[0]) - reference["map"]["log_likelihood"]
    centre = to_flat(vector)
    step = np.array(
        [
            0.05 * s["sigma"] / (m if log else 1.0)
            for s, m, log in zip(
                (reference["posterior_relabelled"][k] for k in KEYS), vector, LOG_UNIFORM
            )
        ]
    )
    jacobian = np.stack(
        [
            (
                target.curves(from_flat(centre + step * e))
                - target.curves(from_flat(centre - step * e))
            )[0]
            / (2 * step[i] * target.noise)
            for i, e in enumerate(np.eye(len(KEYS)))
        ],
        axis=1,
    )
    covariance = 1.3 * np.linalg.inv(jacobian.T @ jacobian)
    root = np.linalg.cholesky(covariance)
    rng, d, nu = np.random.default_rng(seed), len(KEYS), 6.0
    scale = np.sqrt(nu / rng.chisquare(nu, draws))
    normal = rng.standard_normal((draws, d))
    flat = centre + (normal @ root.T) * scale[:, None]
    squared = np.sum(normal**2, axis=1) * scale**2
    log_q = (
        math.lgamma((nu + d) / 2)
        - math.lgamma(nu / 2)
        - 0.5 * d * math.log(nu * math.pi)
        - np.sum(np.log(np.diag(root)))
        - 0.5 * (nu + d) * np.log1p(squared / nu)
    )
    inside = np.all((flat >= FLAT_LOWER) & (flat <= FLAT_UPPER), axis=1)
    log_w = np.full(draws, -np.inf)
    log_w[inside] = target.log_likelihood(from_flat(flat[inside])) - log_q[inside]
    top = log_w.max()
    w = np.exp(log_w - top)
    log_volume = float(np.sum(np.log(FLAT_UPPER - FLAT_LOWER)))
    log_z = top + math.log(w.mean()) - log_volume + protocol.LN_3_FACTORIAL
    return {
        "map_log_likelihood_difference": difference,
        "log_z_importance": float(log_z),
        "log_z_importance_error": float(w.std() / w.mean() / math.sqrt(draws)),
        "importance_ess": float(w.sum() ** 2 / np.sum(w**2)),
        "log_z_reference": reference["log_evidence_normalised"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    for name in ("offset", "run", "report"):
        action = sub.add_parser(name)
        action.add_argument("sampler", choices=sorted(RUNNERS))
        if name == "run":
            action.add_argument("seed", type=int)
        action.add_argument("--settings", default="default")
        action.add_argument("--results-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "check":
        print(json.dumps(check(), indent=2))
        return 0
    if args.action == "offset":
        return measure_offset(args.sampler, args.settings, args.results_root)
    if args.action == "run":
        return run(args.sampler, args.settings, args.seed, args.results_root)
    summary = report(args.sampler, args.settings, args.results_root)
    path = args.results_root / args.sampler / args.settings / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
