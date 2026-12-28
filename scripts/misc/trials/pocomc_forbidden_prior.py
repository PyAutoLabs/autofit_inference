"""
pocoMC's ln Z when part of the prior is forbidden
=================================================

Two parameters in a box with ``x0 < x1`` required, and a unit Gaussian likelihood at the origin, so ln Z is known. The
forbidden half is put in the prior (``prior``) or in the likelihood (``likelihood``). pocoMC is right for the second only:
``Sampler._compute_evidence`` drops the draws which the prior forbids and then averages over the draws it kept.

    python scripts/misc/trials/pocomc_forbidden_prior.py prior 1
    python scripts/misc/trials/pocomc_forbidden_prior.py likelihood 1

Needs ``pocomc`` 1.2.6, and no PyAuto library.
"""

import sys

import numpy as np

DRAWS = 20_000
HALF_BOX = 10.0
AREA = (2 * HALF_BOX) ** 2


class OrderedPrior:
    """Uniform where ``x0 < x1`` in the box, and normalised."""

    dim = 2
    bounds = np.array([[-HALF_BOX, HALF_BOX]] * 2)

    def logpdf(self, x):
        x = np.atleast_2d(x)
        allowed = (np.abs(x) < HALF_BOX).all(axis=1) & (x[:, 0] < x[:, 1])
        return np.where(allowed, np.log(2 / AREA), -np.inf)

    def rvs(self, size=1, random_state=None):
        return np.sort(np.random.uniform(-HALF_BOX, HALF_BOX, (size, 2)), axis=1)


def gaussian(x):
    return -0.5 * np.sum(x**2, axis=1) - np.log(2 * np.pi)


def main() -> None:
    import pocomc
    from scipy.stats import uniform

    where, seed = sys.argv[1], int(sys.argv[2])
    if where == "prior":
        prior, likelihood, exact = OrderedPrior(), gaussian, np.log(1 / AREA)
    elif where == "likelihood":
        prior = pocomc.Prior([uniform(-HALF_BOX, 2 * HALF_BOX)] * 2)
        exact = np.log(0.5 / AREA)

        def likelihood(x):
            return np.where(x[:, 0] < x[:, 1], gaussian(x), -np.inf)
    else:
        raise SystemExit("first argument: prior or likelihood")

    sampler = pocomc.Sampler(prior=prior, likelihood=likelihood, vectorize=True, random_state=seed)
    sampler.run(progress=False)
    before = sampler.calls
    log_evidence, error = sampler._compute_evidence(DRAWS)
    kept = sampler.calls - before
    print(
        f"{where} seed {seed}: ln Z - exact = {log_evidence - exact:+.4f} +/- {error:.4f}; "
        f"{kept} of {DRAWS} draws kept, ln(draws / kept) = {np.log(DRAWS / kept):.4f}"
    )


if __name__ == "__main__":
    main()
