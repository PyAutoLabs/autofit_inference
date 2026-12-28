"""The stand-alone sampler trials: exact ln Z, rule and isolation."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from tooling import build_catalogue
from trials import standalone_sampler as trial

ROOT = Path(__file__).resolve().parents[3]


def test_closed_form_log_z_agrees_with_a_grid_sum():
    target = trial.Gaussian([0.2, 1.0])
    assert target.log_z_grid(0.05) == pytest.approx(target.log_z, abs=1e-8)
    assert trial.Gaussian().outside < 1e-10


def test_a_run_needs_both_log_z_and_medians():
    good = {"status": "complete", "log_z_error": -0.9, "median_offset_sigma": [0.1, -0.4]}
    assert trial.judge(good)["right"]
    assert not trial.judge({**good, "log_z_error": 1.1})["right"]
    assert not trial.judge({**good, "log_z_error": math.nan})["right"]
    assert not trial.judge({**good, "median_offset_sigma": [0.1, -0.6]})["right"]
    assert not trial.judge({**good, "status": "failed: ValueError: x"})["right"]
    assert not trial.judge(None)["right"]


@pytest.mark.parametrize(
    "right, expected", [(10, "yes"), (9, "yes"), (8, "unclear"), (6, "unclear"), (5, "no")]
)
def test_outcome_is_the_cards_rule(right, expected):
    assert trial.outcome(right) == expected


def test_weighted_quantiles():
    values = np.random.default_rng(0).normal(size=200_000)
    low, middle, high = trial.weighted_quantiles(values, np.ones(len(values)), (0.16, 0.5, 0.84))
    assert (low, middle, high) == pytest.approx((-0.9945, 0.0, 0.9945), abs=0.01)


def test_trial_rows_are_never_read_as_results(tmp_path):
    row = {"release_check": True, "sampler": "ultranest", "seed": 100, "status": "complete"}
    path = trial.row_path(tmp_path / "results" / "sampler_trials" / "x", "ultranest", 100)
    # Even a row copied under results/searches/ by mistake is skipped by the catalogue scan.
    for target in (path, tmp_path / "results" / "searches" / "seed100.json"):
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(row))
    assert build_catalogue.scan_rows(tmp_path) == []
    assert build_catalogue.scan_wave2_rows(tmp_path) == []
