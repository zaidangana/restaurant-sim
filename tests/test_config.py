"""Config and runner: parameters match the data, artefacts are produced."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.runner import DEFAULT_CONFIG, load_config, run_baseline


@pytest.fixture(scope="module")
def config():
    return load_config(DEFAULT_CONFIG)


def test_config_matches_refit(config, fit):
    declared = config["fitting"]["service_distribution"]
    assert declared["dist"] == fit["dist"]
    assert declared["shape"] == pytest.approx(fit["shape"], abs=1e-3)
    assert declared["scale"] == pytest.approx(fit["scale"], abs=1e-3)
    assert declared["mean_min"] == pytest.approx(fit["mean"], abs=1e-3)
    assert declared["ks_statistic"] == pytest.approx(fit["ks_statistic"], abs=1e-3)
    gamma = declared["alternatives"]["gamma"]
    assert gamma["shape"] == pytest.approx(fit["candidates"]["gamma"]["shape"], abs=1e-3)


def test_config_matches_concurrency(config, concurrency):
    declared = config["fitting"]["concurrency"]
    assert declared["peak"] == concurrency["peak"]
    assert declared["peak_clock"] == concurrency["peak_clock"]
    assert declared["min_stable_servers"] == concurrency["min_stable_servers"]
    assert declared["offered_load_erlang"] == pytest.approx(
        concurrency["offered_load"], abs=1e-3
    )
    assert config["simulation"]["n_servers"] == concurrency["peak"]


def test_config_matches_dataset(config, dataset, ia_samples):
    assert config["dataset"]["n_records_raw"] == 173
    assert config["dataset"]["n_records_included"] == 134
    assert config["dataset"]["n_records_excluded"] == 39
    assert config["simulation"]["n_customers"] == len(dataset)
    arrival = config["fitting"]["arrival"]
    assert arrival["n_samples"] == ia_samples.size
    assert arrival["mean_inter_arrival_min"] == pytest.approx(
        float(ia_samples.mean()), abs=1e-4
    )
    assert arrival["zero_inter_arrival_share"] == pytest.approx(
        float(np.mean(ia_samples == 0)), abs=1e-3
    )


def test_runner_writes_baseline_artefacts(config, tmp_path):
    summary = run_baseline(config, output_dir=tmp_path)

    csv_path = tmp_path / "baseline.csv"
    json_path = tmp_path / "summary.json"
    wait_png = tmp_path / "wait_time_distribution.png"
    conc_png = tmp_path / "system_concurrency.png"
    for path in (csv_path, json_path, wait_png, conc_png):
        assert path.exists(), f"missing artefact {path}"
    assert wait_png.stat().st_size > 5_000
    assert conc_png.stat().st_size > 5_000

    table = pd.read_csv(csv_path)
    assert list(table.columns) == [
        "customer_id",
        "arrival_time",
        "wait_time",
        "service_time",
        "departure_time",
        "server_id",
    ]
    assert len(table) == 134
    assert table["wait_time"].min() >= 0

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for key in ("meta", "dataset", "fitting", "concurrency", "simulation", "crosscheck", "outputs"):
        assert key in payload
    assert payload["dataset"]["rows_included"] == 134
    assert payload["concurrency"]["peak"] == 59
    assert payload["simulation"]["metrics"]["n_customers"] == 134
    assert payload["simulation"]["metrics"]["n_servers"] == 59
    assert payload["warnings"] == []
    assert payload["crosscheck"]["ks_data_vs_prototype_expon"] > 0.5
    assert summary["meta"]["seed"] == 20261126


def test_runner_seed_override(config, tmp_path):
    first = run_baseline(config, seed=11, output_dir=tmp_path / "a")
    second = run_baseline(config, seed=11, output_dir=tmp_path / "b")
    a = pd.read_csv(tmp_path / "a" / "baseline.csv")
    b = pd.read_csv(tmp_path / "b" / "baseline.csv")
    pd.testing.assert_frame_equal(a, b)
    assert first["meta"]["seed"] == second["meta"]["seed"] == 11


def test_peak_staffing_baseline_has_no_queue(config, tmp_path):
    payload = run_baseline(config, output_dir=tmp_path)
    metrics = payload["simulation"]["metrics"]
    assert metrics["mean_wait_min"] == pytest.approx(0.0, abs=0.01)
    assert metrics["pct_customers_waiting"] == pytest.approx(0.0, abs=0.5)
    assert metrics["utilization"] < 0.6
    assert metrics["max_in_system"] <= 59