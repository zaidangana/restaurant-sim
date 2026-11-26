"""Fitting: candidate selection, KS evidence, peak concurrency, prototype check."""

from __future__ import annotations

import numpy as np
import pytest

from src.fitting import (
    _minutes_to_clock,
    crosscheck_prototype,
    fit_service_distribution,
    peak_concurrency,
    read_prototype,
)


def test_fit_selects_best_candidate(fit):
    assert fit["best"] == fit["dist"]
    assert fit["dist"] in {"gamma", "lognorm"}
    assert set(fit["candidates"]) == {"gamma", "lognorm", "weibull_min", "expon"}


def test_lognormal_beats_gamma_and_exponential(fit):
    candidates = fit["candidates"]
    assert candidates["lognorm"]["ks_statistic"] < candidates["gamma"]["ks_statistic"]
    assert candidates["lognorm"]["ks_statistic"] < candidates["expon"]["ks_statistic"]
    assert candidates["lognorm"]["aic"] < candidates["gamma"]["aic"]
    assert fit["dist"] == "lognorm"


def test_fit_parameters_are_physical(fit):
    assert fit["shape"] > 0
    assert fit["scale"] > 0
    assert fit["loc"] == 0.0
    assert fit["n"] == 134
    assert fit["mean"] == pytest.approx(22.014925, abs=1e-5)
    assert fit["min"] >= 0
    assert 0 < fit["ks_statistic"] < 1


def test_fit_is_deterministic(dataset):
    sample = dataset["duration_min"].to_numpy(dtype=float)
    first = fit_service_distribution(sample)
    second = fit_service_distribution(sample)
    assert first["shape"] == pytest.approx(second["shape"])
    assert first["scale"] == pytest.approx(second["scale"])


def test_fit_rejects_tiny_sample():
    with pytest.raises(ValueError):
        fit_service_distribution(np.array([1.0, 2.0, 3.0]))


def test_peak_concurrency_on_real_data(concurrency):
    assert concurrency["peak"] == 59
    assert concurrency["peak_clock"] == "12:22"
    assert concurrency["peak_time_min"] == pytest.approx(742.0)
    assert 1 < concurrency["average"] < concurrency["peak"]
    assert concurrency["offered_load"] == pytest.approx(25.6522, abs=1e-3)
    assert concurrency["min_stable_servers"] == 27


def test_peak_concurrency_synthetic():
    result = peak_concurrency(
        np.array([0.0, 1.0, 2.0, 10.0]), np.array([5.0, 6.0, 3.0, 12.0])
    )
    assert result["peak"] == 3
    assert result["peak_clock"] == "00:02"
    assert result["n_intervals"] == 4


def test_peak_concurrency_handles_touching_intervals():
    """Half-open intervals: a customer leaving at t does not overlap one arriving at t."""
    result = peak_concurrency(np.array([0.0, 5.0]), np.array([5.0, 10.0]))
    assert result["peak"] == 1


def test_peak_concurrency_validates_vectors():
    with pytest.raises(ValueError):
        peak_concurrency(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        peak_concurrency(np.array([1.0, 2.0]), np.array([3.0]))


def test_minutes_to_clock():
    assert _minutes_to_clock(692) == "11:32"
    assert _minutes_to_clock(742.4) == "12:22"


def test_read_prototype_real_file(prototype):
    assert prototype["found"] is True
    assert prototype["seed"] == 20261126
    assert set(prototype["scenarios"]) == {
        "Skenario_1_Server",
        "Skenario_2_Server",
        "Skenario_3_Server",
    }
    first = prototype["scenarios"]["Skenario_1_Server"]
    assert first["mean_service_min"] == pytest.approx(5.0)
    assert first["n_rows"] == 173
    assert first["last_arrival_min"] == pytest.approx(115.0)
    assert all(0 <= u <= 1 for u in first["u_sample"])
    assert "ASUMSI" in prototype["notes"].get("Waktu pelayanan", "")


def test_crosscheck_flags_prototype_assumption(fit, prototype, dataset):
    report = crosscheck_prototype(
        fit, prototype, dataset["duration_min"].to_numpy(dtype=float)
    )
    assert report["available"] is True
    assert report["prototype_mean_service_min"] == pytest.approx(5.0)
    assert report["fitted_mean_service_min"] == pytest.approx(fit["mean"])
    assert report["mean_ratio_fitted_over_prototype"] == pytest.approx(4.403, abs=1e-2)
    assert report["ks_data_vs_prototype_expon"] > 0.5
    assert any("prototype assumes mean service" in flag for flag in report["flags"])
    assert any("unfiltered" in flag for flag in report["flags"])


def test_crosscheck_handles_missing_prototype(fit):
    report = crosscheck_prototype(fit, {"found": False})
    assert report["available"] is False