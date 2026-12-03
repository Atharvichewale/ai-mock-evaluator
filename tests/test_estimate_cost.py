"""Tests for the deployment cost estimator (scripts/estimate_cost.py)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from estimate_cost import estimate, main  # noqa: E402


def test_defaults_full_exam_on_g4dn_xlarge():
    e = estimate(1000)  # 235 s/sheet, $0.526/h, 24 h window
    assert e.sheets_per_hour == pytest.approx(15.32, abs=0.01)
    assert e.gpu_hours == pytest.approx(65.28, abs=0.01)
    assert e.instances == 3
    assert e.cost_per_sheet_usd == pytest.approx(0.0343, abs=1e-4)
    assert e.cost_per_day_usd == pytest.approx(3 * 24 * 0.526)
    assert e.busy_cost_per_day_usd == pytest.approx(65.28 * 0.526, abs=0.01)
    assert e.cost_per_sheet_inr == pytest.approx(0.0343 * 88, abs=0.01)


def test_shorter_window_needs_more_instances():
    assert estimate(1000, hours_window=8).instances == 9
    assert estimate(100).instances == 1
    assert estimate(0).instances == 0
    # exactly one full window of work fits on one instance
    assert estimate(int(24 * 3600 / 240), seconds_per_sheet=240).instances == 1


def test_invalid_inputs():
    with pytest.raises(ValueError):
        estimate(10, seconds_per_sheet=0)
    with pytest.raises(ValueError):
        estimate(10, hours_window=25)
    with pytest.raises(ValueError):
        estimate(-1)


def test_cli_prints_estimate(capsys):
    assert main(["--sheets-per-day", "100", "--seconds-per-sheet", "46", "--usd-inr", "80"]) == 0
    out = capsys.readouterr().out
    assert "ESTIMATE" in out and "instances needed        : 1" in out and "1 USD = 80 INR" in out
