"""The stand-alone sampler trials: exact ln Z, rule and isolation."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from searches import _protocol as protocol
from tooling import build_catalogue
from trials import standalone_blend as blend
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


def test_blend_model_matches_the_committed_map():
    target = blend.Blend(-math.inf)
    reference = protocol.load_json(protocol.reference_file(ROOT, blend.DATASET, "numpy", 1))
    assert list(blend.KEYS) == reference["map"]["keys"]
    vector = np.asarray(reference["map"]["vector"])
    value = target.log_likelihood(vector)[0]
    assert value == pytest.approx(reference["map"]["log_likelihood"], abs=1e-8)
    assert blend.from_flat(blend.to_flat(vector)) == pytest.approx(vector, rel=1e-12)
    swapped = vector[[3, 4, 5, 0, 1, 2, 6, 7, 8, 9]]
    assert target.log_likelihood(swapped)[0] == -math.inf
    free = blend.Blend(-math.inf, ordered=False)
    assert free.log_likelihood(swapped)[0] == pytest.approx(value, abs=1e-8)
    assert target.evaluations == 2


def test_blend_rows_use_the_committed_judge():
    """The reference's own posterior is accepted; a wrong ln Z or a crash is not."""
    reference = protocol.load_json(protocol.reference_file(ROOT, blend.DATASET, "numpy", 1))
    offset = {"offset": -protocol.LN_3_FACTORIAL, "validated": True}
    row = {
        "release_check": True,
        "schema_version": 1,
        "protocol_id": protocol.PROTOCOL_IDS[2],
        "wave": 2,
        "sampler": "ultranest",
        "task": "evidence",
        "model": "gaussian_x3",
        "dataset": blend.DATASET,
        "data_seed": 1,
        "backend": "numpy",
        "assertion_mechanism": "raise_resample",
        "status": "complete",
        "completed": True,
        "likelihood_evals": 1,
        "log_evidence": reference["log_evidence_normalised"] - protocol.LN_3_FACTORIAL,
        **{k: reference[k] for k in ("posterior_relabelled", "modes", "ppc_chi2")},
    }
    assert blend.judge(row, offset)["accepted"]
    assert blend.judge(row, offset)["log_z_error"] == pytest.approx(0.0, abs=1e-9)
    assert not blend.judge({**row, "log_evidence": row["log_evidence"] + 1.1}, offset)["accepted"]
    assert not blend.judge(row, {"offset": None, "validated": False})["accepted"]
    assert not blend.judge({**row, "status": "failed: x", "completed": False}, offset)["accepted"]
    assert blend.judge(None, offset)["verdict"] == "open"
    assert [blend.outcome(*n) for n in ((9, 1), (3, 0), (8, 2), (4, 5))] == [
        "yes",
        "unclear",
        "unclear",
        "no",
    ]


def test_each_blend_setting_has_its_own_offset(tmp_path):
    """An offset measured for one setting never judges the rows of another."""
    default, stepping = (
        blend.offset_path(tmp_path, "ultranest", name) for name in ("default", "slice_20")
    )
    assert default == tmp_path / "ultranest" / "offset.json"
    default.parent.mkdir(parents=True)
    default.write_text(json.dumps({"offset": 0.0, "validated": True}))
    assert blend.report("ultranest", "default", tmp_path)["offset"] == 0.0
    assert blend.report("ultranest", "slice_20", tmp_path)["offset"] is None
    assert stepping.parent.name == "slice_20"


def test_the_smaller_ultranest_card_has_its_own_rule(tmp_path):
    rule = blend.CARD_RULES["ultranest", "slice_20"]
    limits = {k: rule[k] for k in ("yes", "no")}
    found = [blend.outcome(*n, **limits) for n in ((6, 0), (5, 0), (5, 1), (3, 3))]
    assert found == ["yes", "unclear", "unclear", "no"]
    assert blend.report("ultranest", "slice_20", tmp_path)["seeds"] == list(range(200, 206))
    assert len(blend.report("pocomc", "default", tmp_path)["seeds"]) == 10
