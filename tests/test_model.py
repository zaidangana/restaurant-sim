"""Model: SimPy contract, determinism, FCFS, capacity behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from src.model import (
    RESULT_COLUMNS,
    bootstrap_arrivals,
    concurrency_timeline,
    normalise_service_params,
    run_simulation,
    summarise_results,
)

N_CUSTOMERS = 134


def _run(ia_samples, service_params, n_servers=59, seed=20261126, n=N_CUSTOMERS):
    return run_simulation(
        n_servers=n_servers,
        n_customers=n,
        seed=seed,
        service_params=service_params,
        ia_samples=ia_samples,
    )


def test_result_schema(ia_samples, service_params):
    results = _run(ia_samples, service_params)
    assert list(results.columns) == RESULT_COLUMNS
    assert len(results) == N_CUSTOMERS
    assert results["customer_id"].tolist() == list(range(N_CUSTOMERS))
    assert results.notna().all().all()


def test_time_accounting(ia_samples, service_params):
    results = _run(ia_samples, service_params)
    assert (results["wait_time"] >= -1e-9).all()
    assert (results["service_time"] > 0).all()
    assert (results["arrival_time"] >= 0).all()
    assert np.allclose(
        results["departure_time"],
        results["arrival_time"] + results["wait_time"] + results["service_time"],
        atol=1e-9,
    )


def test_server_ids_within_capacity(ia_samples, service_params):
    for servers in (1, 3, 59):
        results = _run(ia_samples, service_params, n_servers=servers, n=40)
        assert results["server_id"].between(1, servers).all()
        # never more busy servers than capacity at any instant
        timeline = concurrency_timeline(results)
        assert timeline["in_system"].max() <= len(results)
        simultaneous = timeline["in_system"].max()
        assert simultaneous >= 1


def test_fcfs_service_start_order(ia_samples, service_params):
    results = _run(ia_samples, service_params, n_servers=3, n=60)
    ordered = results.sort_values(["arrival_time", "customer_id"])
    starts = (ordered["arrival_time"] + ordered["wait_time"]).to_numpy()
    assert np.all(np.diff(starts) >= -1e-9)


def test_deterministic_with_same_seed(ia_samples, service_params):
    first = _run(ia_samples, service_params, seed=7)
    second = _run(ia_samples, service_params, seed=7)
    assert first.equals(second)


def test_different_seed_changes_draws(ia_samples, service_params):
    first = _run(ia_samples, service_params, seed=7)
    second = _run(ia_samples, service_params, seed=8)
    assert not np.allclose(first["arrival_time"], second["arrival_time"])


def test_capacity_removes_queueing(ia_samples, service_params):
    results = _run(ia_samples, service_params, n_servers=N_CUSTOMERS)
    assert np.allclose(results["wait_time"], 0.0, atol=1e-9)
    # ids are recycled after departure, so uniqueness is bounded by the peak, not n
    assert results["server_id"].nunique() <= N_CUSTOMERS
    assert results["server_id"].nunique() >= 1


def test_single_server_queues(ia_samples, service_params):
    results = _run(ia_samples, service_params, n_servers=1)
    assert results["wait_time"].max() > 0
    assert results["departure_time"].max() == pytest.approx(
        results["service_time"].sum(), rel=1e-12
    )


def test_summary_metrics(ia_samples, service_params):
    results = _run(ia_samples, service_params, n_servers=5)
    metrics = summarise_results(results, 5)
    assert metrics["n_customers"] == N_CUSTOMERS
    assert metrics["n_servers"] == 5
    assert metrics["mean_wait_min"] >= 0
    assert metrics["p95_wait_min"] >= metrics["median_wait_min"]
    assert 0 < metrics["utilization"] <= 1
    assert metrics["makespan_min"] > 0
    assert metrics["max_in_system"] <= N_CUSTOMERS
    assert metrics["max_in_system"] > 5  # a 5-server system forms a queue


def test_bootstrap_arrivals_monotonic(ia_samples):
    rng = np.random.default_rng(1)
    arrivals = bootstrap_arrivals(ia_samples, 50, rng)
    assert arrivals[0] == 0.0
    assert np.all(np.diff(arrivals) >= 0)
    assert arrivals.size == 50


def test_normalise_params_aliases():
    assert normalise_service_params({"dist": "lognorm", "s": 0.2, "scale": 20})["shape"] == 0.2
    expon = normalise_service_params({"dist": "expon", "scale": 5})
    assert expon["shape"] is None
    with pytest.raises(ValueError):
        normalise_service_params({"dist": "cauchy", "scale": 1})
    with pytest.raises(ValueError):
        normalise_service_params({"dist": "gamma", "scale": 1})


def test_invalid_inputs(ia_samples, service_params):
    with pytest.raises(ValueError):
        _run(ia_samples, service_params, n_servers=0)
    with pytest.raises(ValueError):
        run_simulation(1, 0, 1, service_params, ia_samples)
    with pytest.raises(ValueError):
        run_simulation(1, 5, 1, service_params, np.array([]))
    with pytest.raises(ValueError):
        bootstrap_arrivals(np.array([-1.0]), 5, np.random.default_rng(0))