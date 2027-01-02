"""The settings trials (``scripts/misc/trials/``): rule, judge wiring and isolation."""

import json
from pathlib import Path

import pytest
from searches import _protocol as protocol
from searches import _wave2 as wave2
from searches._runner import SAMPLERS
from tooling import build_catalogue
from trials import paired_trial, settings_trial

ROOT = Path(__file__).resolve().parents[3]
TRIALS = ROOT / "results" / "settings_trials"


@pytest.mark.parametrize(
    "gain, expected", [(-3, "no"), (1, "no"), (2, "unclear"), (4, "unclear"), (5, "yes")]
)
def test_outcome_is_the_cards_rule(gain, expected):
    assert paired_trial.outcome(gain) == expected


def test_missing_and_failed_rows_count_as_rejected():
    failed = {
        "dataset": "gaussian_x3_blend",
        "backend": "jax_cpu",
        "data_seed": 1,
        "assertion_mechanism": "xp_where_penalty",
        "model": "gaussian_x3",
        "wave": 2,
        "protocol_id": "gaussian_x3@2",
        "sampler": "nss",
        "task": "evidence",
        "status": "failed: ValueError: x",
        "completed": False,
    }
    offsets = protocol.load_json(protocol.offsets_file(ROOT))
    attempts = [paired_trial.judge(None, offsets), paired_trial.judge(failed, offsets)]
    assert [a["accepted"] for a in attempts] == [False, False]
    summary = paired_trial.summarise(attempts)
    assert (summary["accepted"], summary["attempts"]) == (0, 2)
    assert summary["fit_wall_s_per_accepted"] is None


def test_register_never_changes_a_committed_setting():
    before = dict(SAMPLERS["nss"].settings["n_live_200_mcmc_steps_50"])
    settings_trial.register("nss", "n_live_200_mcmc_steps_50")
    assert SAMPLERS["nss"].settings["n_live_200_mcmc_steps_50"] == before
    committed = {(s, n) for s, spec in SAMPLERS.items() for n in spec.settings}
    trials = {(s, n) for s, names in settings_trial.TRIAL_SETTINGS.items() for n in names}
    assert not committed & trials


def test_register_runs_a_committed_setting_which_is_on_no_menu(monkeypatch):
    """The next wave's NSS entry is committed but not on the wave-2 menu, so its timeout
    probe runs through ``settings_trial.py``, which opens this process's menu alone."""
    monkeypatch.setattr(wave2, "SETTINGS", dict(wave2.SETTINGS))
    settings_trial.register("nss", "n_live_800_mcmc_steps_50")
    assert wave2.SETTINGS["nss"] == ("n_live_200_mcmc_steps_50", "n_live_800_mcmc_steps_50")
    assert SAMPLERS["nss"].settings["n_live_800_mcmc_steps_50"]["n_live"] == 800
    # A search without a menu of its own runs every registered entry: nothing to open.
    settings_trial.register("dynesty_static", "nlive_200")
    assert "dynesty_static" not in wave2.SETTINGS


def test_trial_rows_stay_out_of_scored_results(tmp_path):
    paths = sorted(TRIALS.rglob("search_seed*.json"))
    assert paths
    for path in paths:
        row = json.loads(path.read_text())
        assert row["release_check"] is True
        assert wave2.admit(row) is not None
    # Even a row copied under results/searches/ by mistake is skipped by the catalogue scan.
    copy = tmp_path / "results" / "searches" / paths[0].name
    copy.parent.mkdir(parents=True)
    copy.write_text(paths[0].read_text())
    assert build_catalogue.scan_rows(tmp_path) == []
    assert build_catalogue.scan_wave2_rows(tmp_path) == []
