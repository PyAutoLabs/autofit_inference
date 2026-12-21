"""``--release-check``: a wave-2 gaussian_x3 cell run at the installed PyAutoFit, stamped
``release_check: true`` and kept out of everything the scored wave reads."""

import json
import os
from pathlib import Path

import pytest
from searches import _protocol as protocol
from searches import _runner as runner
from searches import _wave2 as wave2
from test_wave2 import scored_row

from _autofit_inference_cli import parse_inference_cli

ROOT = wave2.ROOT
OFF_PIN = "f" * 40


def _rc_cli(results_root):
    argv = ["--wave", "2", "--release-check"]
    if results_root is not None:
        argv += ["--results-root", str(results_root)]
    return parse_inference_cli(argv)


def _keep_env(monkeypatch):
    """run_search exports the backend env into os.environ: restore it after the test."""
    for key in ("JAX_ENABLE_X64", "PYAUTO_DISABLE_JAX", "JAX_PLATFORMS", "NPROC"):
        if key in os.environ:
            monkeypatch.setenv(key, os.environ[key])
        else:
            monkeypatch.delenv(key, raising=False)


# --- the flag ---------------------------------------------------------------------------


def test_flag_parses_and_defaults_off():
    assert parse_inference_cli([]).release_check is False
    assert parse_inference_cli(["--wave", "2"]).release_check is False
    assert parse_inference_cli(["--wave", "2", "--release-check"]).release_check is True


def test_flag_is_refused_off_wave_2(capsys):
    with pytest.raises(SystemExit) as exc:
        parse_inference_cli(["--release-check"])
    assert exc.value.code == 2
    assert "--release-check" in capsys.readouterr().err


# --- the refusals -----------------------------------------------------------------------


def test_a_family_model_is_refused(tmp_path):
    why = runner.release_check_refusal(_rc_cli(tmp_path), ROOT, "correlated_nd")
    assert why and "gaussian_x3" in why


def test_a_missing_results_root_is_refused():
    why = runner.release_check_refusal(_rc_cli(None), ROOT, "gaussian_x3")
    assert why and "--results-root" in why


@pytest.mark.parametrize(
    "rel",
    ["", "results/searches", "results/searches/x", "results/searches/x/y"],
)
def test_a_root_whose_rows_land_in_results_searches_is_refused(tmp_path, rel):
    root = tmp_path / "repo"
    why = runner.release_check_refusal(_rc_cli(root / rel if rel else root), root, "gaussian_x3")
    assert why and "never feeds a scored wave" in why


def test_a_relative_root_resolves_against_the_working_directory(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "results").mkdir(parents=True)
    monkeypatch.chdir(root)
    why = runner.release_check_refusal(_rc_cli(Path("results/searches/x")), root, "gaussian_x3")
    assert why and "never feeds a scored wave" in why
    ok = runner.release_check_refusal(
        _rc_cli(Path("results/release_checks/pyautofit_x")), root, "gaussian_x3"
    )
    assert ok is None


def test_a_root_outside_results_searches_is_accepted(tmp_path):
    root = tmp_path / "repo"
    for rel in ("results/release_checks/pyautofit_2026.12.20.1", "results/searchesX", "../rc"):
        assert runner.release_check_refusal(_rc_cli(root / rel), root, "gaussian_x3") is None


def test_run_search_refuses_before_spending_a_run(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):  # pragma: no cover - reaching it is the failure
        raise AssertionError("set_backend_env reached")

    monkeypatch.setattr(runner, "set_backend_env", boom)
    base = ["--wave", "2", "--release-check", "--output-dir", str(tmp_path / "o")]
    assert runner.run_search("nautilus", "gaussian_x3_blend", "gaussian_x3", argv=base) == 2
    argv = base + ["--results-root", str(ROOT / "results" / "searches" / "x")]
    assert runner.run_search("nautilus", "gaussian_x3_blend", "gaussian_x3", argv=argv) == 2
    argv = base + ["--results-root", str(tmp_path)]
    assert runner.run_search("nautilus", "corr_gaussian_d20", "correlated_nd", argv=argv) == 2
    assert capsys.readouterr().err.count("ERROR: --release-check") == 3


# --- the pin and the stamped row --------------------------------------------------------


def test_off_the_pin_wave_2_is_still_refused_without_the_flag(tmp_path, monkeypatch, capsys):
    pytest.importorskip("autofit")
    _keep_env(monkeypatch)
    monkeypatch.setattr(runner, "library_revisions", lambda: {"autofit": OFF_PIN})
    argv = ["--wave", "2", "--output-dir", str(tmp_path / "o"), "--results-root", str(tmp_path)]
    assert runner.run_search("nautilus", "gaussian_x3_blend", "gaussian_x3", argv=argv) == 2
    assert wave2.PYAUTOFIT_PIN in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.json"))


def test_a_release_check_row_is_stamped_and_judged_under_wave_2(tmp_path, monkeypatch, capsys):
    pytest.importorskip("autofit")

    class Boom(RuntimeError):
        pass

    class FailingSearch:
        paths = None

        def fit(self, model, analysis):
            raise Boom("simulated crash")

    _keep_env(monkeypatch)
    monkeypatch.setattr(
        runner, "library_revisions", lambda: {"autonerves": None, "autofit": OFF_PIN}
    )
    monkeypatch.setattr(runner, "build_search", lambda *a, **k: FailingSearch())
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")
    argv = [
        "--wave",
        "2",
        "--release-check",
        "--seed",
        "0",
        "--output-dir",
        str(tmp_path / "output"),
        "--results-root",
        str(tmp_path / "rows"),
    ]
    with pytest.raises(Boom):
        runner.run_search("nautilus", "gaussian_x3_blend", "gaussian_x3", argv=argv)
    assert "[release check]" in capsys.readouterr().out
    (path,) = (tmp_path / "rows" / "results" / "searches").rglob("*.json")
    row = json.loads(path.read_text())
    assert row["release_check"] is True
    assert row["wave"] == 2 and row["pilot"] is False
    assert row["protocol_id"] == "gaussian_x3@2"
    assert row["pyautofit_commit"] == OFF_PIN
    assert row["scientific"]["protocol_id"] == "gaussian_x3@2"
    assert protocol.is_release_check(row)


# --- never a scored row -----------------------------------------------------------------


def test_admit_refuses_a_release_check_first():
    assert wave2.admit(scored_row()) is None
    assert wave2.admit(scored_row(release_check=True)) == (
        "a release check, never a scored wave-2 row"
    )
    # First check: even an off-pin, off-menu release check gets the release-check reason.
    why = wave2.admit(scored_row(release_check=True, pyautofit_commit=OFF_PIN, seed=99))
    assert why == "a release check, never a scored wave-2 row"


def _plant(tmp_path, row):
    path = tmp_path / "results/searches/gaussian_x3_blend/data_seed1/nss/x/search_seed0.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(row))
    return path


def test_scans_skip_a_release_check_row(tmp_path):
    import build_catalogue as catalogue
    import write_probe_timeouts
    from searches import judge_correlated_nd, judge_wave2

    _plant(tmp_path, {"schema_version": 1, **scored_row(release_check=True)})
    assert catalogue.scan_rows(tmp_path) == []
    assert catalogue.scan_wave2_rows(tmp_path) == []
    assert judge_wave2.wave2_rows(tmp_path) == []
    assert write_probe_timeouts.wave2_rows(tmp_path) == []
    assert judge_correlated_nd.family_rows(tmp_path) == []
    # The control: the same row without the stamp is scanned.
    (tmp_path / "results").rename(tmp_path / "gone")
    _plant(tmp_path, {"schema_version": 1, **scored_row()})
    assert len(catalogue.scan_wave2_rows(tmp_path)) == 1
    assert len(judge_wave2.wave2_rows(tmp_path)) == 1


def test_exporter_skips_a_release_check_row(tmp_path):
    import export_inference_summary as exporter

    fixtures = ROOT / "scripts" / "misc" / "test" / "fixtures"
    source = (
        fixtures
        / "root/results/searches/gaussian_x3_blend/data_seed1/nautilus/n_live_100"
        / "local_numpy_fp64/search_seed0.json"
    )
    row = json.loads(source.read_text())

    def build(rows_root):
        return exporter.build(
            fixtures / "root", "0" * 40, "2026-10-08T10:00:00+00:00", rows_root=rows_root
        )

    stamped = {**row, **scored_row(release_check=True)}
    _plant(tmp_path, stamped)
    doc = build(tmp_path)
    assert doc["records"] == [] and doc["coverage"]["excluded"] == []
    # The control: unstamped, the same wave-2 row is listed (refused off the pin).
    stamped.pop("release_check")
    _plant_path = next((tmp_path / "results").rglob("*.json"))
    _plant_path.write_text(json.dumps(stamped))
    doc = build(tmp_path)
    assert doc["coverage"]["excluded"][0]["status"] == "refused"
