"""Try a sampler PyAutoFit cannot run, on a Gaussian whose ln Z is known exactly.

    python scripts/misc/trials/standalone_sampler.py check
    python scripts/misc/trials/standalone_sampler.py run ultranest 100 --results-root results/sampler_trials/<name>
    python scripts/misc/trials/standalone_sampler.py report ultranest --results-root results/sampler_trials/<name>

``run`` calls the package directly at its own default settings, one seed per process. It
needs only numpy, scipy and the package, so it can use a virtual environment of its own.
``check`` tests the closed-form ln Z by summing the same likelihood over a grid. ``report``
applies the rule of the card to the committed rows; a seed with no row, or a failed row,
counts as wrong.

Rows live under ``results/sampler_trials/``, which the exporter, the catalogue and the
scored waves never read. They also carry the ``release_check`` stamp, which those readers skip.
"""

import argparse
import datetime
import json
import math
import statistics
import time
from importlib import metadata
from pathlib import Path

import numpy as np

#: The target: five correlated parameters, each with a uniform prior from -10 to 10.
DIMENSION = 5
HALF_WIDTH = 10.0
STRUCTURE_SEED = 20261228
#: Standard deviations along the (randomly rotated) principal axes.
AXIS_SIGMA = np.geomspace(0.2, 1.0, DIMENSION)

SEEDS = tuple(range(100, 110))
#: The rule: a run is right when both hold.
LOG_Z_TOLERANCE = 1.0
MEDIAN_TOLERANCE_SIGMA = 0.5

#: Packages whose versions are recorded with every row.
PACKAGES = ("ultranest", "pocomc", "numpy", "scipy", "torch", "zuko")


class Gaussian:
    """``ln L = -chi^2 / 2``, not normalised, so ln Z also tests the determinant."""

    def __init__(self, axis_sigma=AXIS_SIGMA, structure_seed=STRUCTURE_SEED):
        axis_sigma = np.asarray(axis_sigma, dtype=float)
        rng = np.random.default_rng(structure_seed)
        self.dimension = len(axis_sigma)
        rotation, _ = np.linalg.qr(rng.standard_normal((self.dimension, self.dimension)))
        self.mean = rng.uniform(-3.0, 3.0, self.dimension)
        self.covariance = (rotation * axis_sigma**2) @ rotation.T
        self.sigma = np.sqrt(np.diag(self.covariance))
        self.precision = np.linalg.inv(self.covariance)
        self.evaluations = 0

    def log_likelihood(self, theta):
        delta = np.atleast_2d(theta) - self.mean
        self.evaluations += len(delta)
        return -0.5 * np.einsum("ij,jk,ik->i", delta, self.precision, delta)

    @property
    def log_z(self) -> float:
        """Closed form. The mass outside the box is ignored; ``outside`` bounds it."""
        _, log_det = np.linalg.slogdet(self.covariance)
        log_volume = self.dimension * math.log(2.0 * HALF_WIDTH)
        return 0.5 * (self.dimension * math.log(2.0 * math.pi) + log_det) - log_volume

    @property
    def outside(self) -> float:
        """Upper bound on the posterior mass outside the prior box."""
        nearest = (HALF_WIDTH - np.abs(self.mean)) / self.sigma
        return float(sum(math.erfc(x / math.sqrt(2.0)) for x in nearest))

    def log_z_grid(self, step: float, span: float = 6.5) -> float:
        """ln Z by adding up the likelihood on a grid over the prior box. It uses no
        determinant and no closed form. ``step`` is in parameter units."""
        axes = []
        for mean, sigma in zip(self.mean, self.sigma):
            low, high = max(-HALF_WIDTH, mean - span * sigma), min(HALF_WIDTH, mean + span * sigma)
            axes.append(np.arange(low + 0.5 * step, high, step))
        rest = np.stack([g.ravel() for g in np.meshgrid(*axes[1:], indexing="ij")], axis=1)
        total = 0.0
        for first in axes[0]:
            theta = np.column_stack([np.full(len(rest), first), rest])
            total += float(np.exp(self.log_likelihood(theta)).sum())
        log_volume = self.dimension * math.log(2.0 * HALF_WIDTH)
        return math.log(total) + self.dimension * math.log(step) - log_volume


def weighted_quantiles(values, weights, quantiles) -> list[float]:
    order = np.argsort(values)
    cumulative = np.cumsum(np.asarray(weights)[order])
    positions = (cumulative - 0.5 * np.asarray(weights)[order]) / cumulative[-1]
    return [float(q) for q in np.interp(quantiles, positions, np.asarray(values)[order])]


def run_ultranest(target: Gaussian, seed: int) -> dict:
    """``ReactiveNestedSampler`` with every ``run`` argument at its default."""
    import ultranest

    np.random.seed(seed)
    sampler = ultranest.ReactiveNestedSampler(
        [f"x{i}" for i in range(target.dimension)],
        target.log_likelihood,
        lambda cube: HALF_WIDTH * (2.0 * cube - 1.0),
        vectorized=True,
    )
    result = sampler.run(show_status=False, viz_callback=False)
    weighted = result["weighted_samples"]
    return {
        "log_z": float(result["logz"]),
        "log_z_error_reported": float(result["logzerr"]),
        "evaluations_reported": int(result["ncall"]),
        "ess_reported": float(result["ess"]),
        "converged_reported": bool(result["insertion_order_MWW_test"]["converged"]),
        "samples": np.asarray(weighted["points"]),
        "weights": np.asarray(weighted["weights"]),
    }


def run_pocomc(target: Gaussian, seed: int) -> dict:
    """``Sampler`` and ``run`` with every argument at its default."""
    import pocomc
    from scipy.stats import uniform

    prior = pocomc.Prior([uniform(-HALF_WIDTH, 2.0 * HALF_WIDTH)] * target.dimension)
    sampler = pocomc.Sampler(prior, target.log_likelihood, vectorize=True, random_state=seed)
    sampler.run(progress=False)
    samples, weights, _, _ = sampler.posterior()
    log_z, error = sampler.evidence()
    return {
        "log_z": float(log_z),
        "log_z_error_reported": float(error),
        "evaluations_reported": int(sampler.calls),
        "ess_reported": float(np.sum(weights) ** 2 / np.sum(weights**2)),
        "converged_reported": None,
        "samples": np.asarray(samples),
        "weights": np.asarray(weights),
    }


RUNNERS = {"ultranest": run_ultranest, "pocomc": run_pocomc}


def versions() -> dict:
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def judge(row: dict | None) -> dict:
    """One seed against the card's rule. A missing or failed row is wrong."""
    if row is None or row.get("status") != "complete":
        return {"right": False, "log_z_ok": False, "medians_ok": False}
    log_z_ok = bool(abs(row["log_z_error"]) <= LOG_Z_TOLERANCE)
    medians_ok = bool(max(abs(x) for x in row["median_offset_sigma"]) <= MEDIAN_TOLERANCE_SIGMA)
    return {"right": log_z_ok and medians_ok, "log_z_ok": log_z_ok, "medians_ok": medians_ok}


def outcome(right: int) -> str:
    """The card's rule, for 10 seeds."""
    return "yes" if right >= 9 else "no" if right <= 5 else "unclear"


def row_path(root: Path, sampler: str, seed: int) -> Path:
    return Path(root) / sampler / f"seed{seed}.json"


def run(sampler: str, seed: int, root: Path) -> int:
    path = row_path(root, sampler, seed)
    if path.exists():
        raise SystemExit(f"{path} exists: a seed is run once")
    target = Gaussian()
    row = {
        "trial": True,
        "release_check": True,  # the stamp every scored reader already skips
        "sampler": sampler,
        "seed": seed,
        "settings": "package defaults",
        "versions": versions(),
        "exact_log_z": target.log_z,
        "started": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    start = time.perf_counter()
    try:
        result = RUNNERS[sampler](target, seed)
        samples, weights = result.pop("samples"), result.pop("weights")
        marginals = [
            weighted_quantiles(samples[:, i], weights, (0.16, 0.5, 0.84))
            for i in range(target.dimension)
        ]
        row.update(result)
        row["log_z_error"] = row["log_z"] - target.log_z
        row["median_offset_sigma"] = [
            (m[1] - mean) / sigma for m, mean, sigma in zip(marginals, target.mean, target.sigma)
        ]
        # The 16 to 84 % half-width of a unit normal is 0.9945.
        row["width_ratio"] = [
            (m[2] - m[0]) / (2.0 * 0.9944579 * sigma) for m, sigma in zip(marginals, target.sigma)
        ]
        row["status"] = "complete" if math.isfinite(row["log_z"]) else "failed: ln Z not finite"
    except Exception as error:  # a crash is a result here: it counts as wrong
        row["status"] = f"failed: {type(error).__name__}: {error}"
    row["evaluations"] = target.evaluations
    row["wall_s_shared_machine"] = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2) + "\n")
    print(sampler, seed, row["status"], row.get("log_z_error"), row["evaluations"], judge(row))
    return 0


def report(sampler: str, root: Path, seeds=SEEDS) -> dict:
    rows = {}
    for seed in seeds:
        path = row_path(root, sampler, seed)
        rows[seed] = json.loads(path.read_text()) if path.exists() else None
    verdicts = {seed: judge(row) for seed, row in rows.items()}
    done = [row for row in rows.values() if row is not None and row["status"] == "complete"]
    errors = [row["log_z_error"] for row in done]
    right = sum(v["right"] for v in verdicts.values())
    evaluations = [row["evaluations"] for row in done]
    return {
        "sampler": sampler,
        "exact_log_z": Gaussian().log_z,
        "seeds": list(seeds),
        "right": right,
        "log_z_right": sum(v["log_z_ok"] for v in verdicts.values()),
        "medians_right": sum(v["medians_ok"] for v in verdicts.values()),
        "outcome": outcome(right),
        "complete": len(done),
        "log_z_error_mean": statistics.mean(errors) if errors else None,
        "log_z_error_sd": statistics.stdev(errors) if len(errors) > 1 else None,
        "log_z_error_largest": max(map(abs, errors)) if errors else None,
        "log_z_error_reported_median": statistics.median(r["log_z_error_reported"] for r in done)
        if done
        else None,
        "median_offset_largest_sigma": max(max(map(abs, r["median_offset_sigma"])) for r in done)
        if done
        else None,
        "width_ratio_range": [
            min(min(r["width_ratio"]) for r in done),
            max(max(r["width_ratio"]) for r in done),
        ]
        if done
        else None,
        "evaluations_median": statistics.median(evaluations) if evaluations else None,
        "evaluations_range": [min(evaluations), max(evaluations)] if evaluations else None,
    }


def check() -> int:
    """The closed-form ln Z against a grid sum, in 5 dimensions and in 2."""
    for sigmas, steps in ((AXIS_SIGMA, (0.26, 0.22)), (AXIS_SIGMA[[0, -1]], (0.05, 0.02))):
        target = Gaussian(sigmas)
        print(f"{target.dimension} parameters: closed form {target.log_z:.9f}")
        print(f"  posterior mass outside the prior box below {target.outside:.1e}")
        for step in steps:
            grid = target.log_z_grid(step)
            print(f"  grid step {step}: {grid:.9f}, difference {grid - target.log_z:+.1e}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    for name in ("run", "report"):
        action = sub.add_parser(name)
        action.add_argument("sampler", choices=sorted(RUNNERS))
        if name == "run":
            action.add_argument("seed", type=int)
        action.add_argument("--results-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "check":
        return check()
    if args.action == "run":
        return run(args.sampler, args.seed, args.results_root)
    summary = report(args.sampler, args.results_root)
    path = args.results_root / args.sampler / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
