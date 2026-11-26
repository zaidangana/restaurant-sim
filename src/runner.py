"""Run one baseline replication and persist CSV / JSON / PNG artefacts."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allows ``python src/runner.py`` as well
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy import stats

from src import __version__
from src.fitting import (
    crosscheck_prototype,
    fit_service_distribution,
    peak_concurrency,
    read_prototype,
)
from src.loader import (
    DATA_PATH,
    FILTER_COLUMN,
    PROTOTYPE_PATH,
    SHEET_NAME,
    clean_dataset,
    filter_included,
    inter_arrival_samples,
    load_raw,
    summarise_dataset,
)
from src.model import (
    concurrency_timeline,
    normalise_service_params,
    run_simulation,
    summarise_results,
)

DEFAULT_CONFIG = ROOT / "config" / "default.yaml"
DEFAULT_OUTPUT = ROOT / "outputs" / "baseline"
PARAM_TOLERANCE = 1e-3


def load_config(path: str | Path | None = None) -> dict:
    """Read the YAML scenario configuration (empty dict when absent)."""
    resolved = Path(path) if path is not None else DEFAULT_CONFIG
    if not resolved.exists():
        raise FileNotFoundError(f"config not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError(f"config must be a mapping: {resolved}")
    return config


def _resolve(root: Path, value: str | Path | None, default: Path) -> Path:
    if value is None:
        return default
    candidate = Path(value)
    return candidate if candidate.is_absolute() else root / candidate


def _count_rows(path: Path, sheet: str) -> int:
    return int(len(load_raw(path, sheet)))


def _configured_params(config: dict) -> dict | None:
    distribution = (config.get("fitted") or {}).get("service_distribution")
    if not distribution:
        return None
    return {
        "dist": distribution.get("dist"),
        "shape": distribution.get("shape"),
        "loc": distribution.get("loc", 0.0),
        "scale": distribution.get("scale"),
    }


def _drift_warnings(configured: dict, fitted: dict) -> list[str]:
    warnings: list[str] = []
    if configured.get("dist") != fitted["dist"]:
        warnings.append(
            f"config distribution {configured.get('dist')!r} != refit {fitted['dist']!r}"
        )
    for key in ("shape", "scale"):
        expected = fitted.get(key)
        actual = configured.get(key)
        if expected is None or actual is None:
            continue
        if abs(float(actual) - float(expected)) > PARAM_TOLERANCE:
            warnings.append(
                f"config {key}={actual} drifts from refit {expected:.6f} "
                f"(> {PARAM_TOLERANCE})"
            )
    return warnings


def _plot_wait_distribution(results: pd.DataFrame, fit: dict, prototype: dict, target: Path) -> None:
    waits = results["wait_time"].to_numpy(dtype=float)
    observed = results["service_time"].to_numpy(dtype=float)

    figure, (left, right) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    left.hist(waits, bins=max(10, int(np.sqrt(waits.size))), color="#3d5a80", edgecolor="white")
    left.set_xlim(left=0.0)
    if waits.max() > 1e-9:
        left.axvline(waits.mean(), color="#ee6c4d", linestyle="--", label=f"mean {waits.mean():.2f} min")
        left.axvline(np.percentile(waits, 95), color="#293241", linestyle=":", label=f"P95 {np.percentile(waits, 95):.2f} min")
        left.legend(frameon=False)
    else:
        left.annotate(
            "no queueing: every arrival finds a free server\n(peak-staffing baseline)",
            xy=(0.5, 0.85),
            xycoords="axes fraction",
            ha="center",
            fontsize=9,
            color="#293241",
        )
    left.set_title("Baseline waiting time")
    left.set_xlabel("wait (minutes)")
    left.set_ylabel("customers")

    sorted_service = np.sort(observed)
    empirical_cdf = np.arange(1, sorted_service.size + 1) / sorted_service.size
    right.step(sorted_service, empirical_cdf, where="post", color="#293241", label="simulated sample")

    grid = np.linspace(max(sorted_service.min(), 1e-3), sorted_service.max() * 1.05, 300)
    if fit["dist"] == "lognorm":
        fitted_cdf = stats.lognorm.cdf(grid, fit["shape"], loc=fit["loc"], scale=fit["scale"])
        right.plot(grid, fitted_cdf, color="#3d5a80", label=f"lognorm fit (KS {fit['ks_statistic']:.3f})")
    elif fit["dist"] == "gamma":
        fitted_cdf = stats.gamma.cdf(grid, fit["shape"], loc=fit["loc"], scale=fit["scale"])
        right.plot(grid, fitted_cdf, color="#3d5a80", label=f"gamma fit (KS {fit['ks_statistic']:.3f})")

    proto_mean = (prototype.get("scenarios", {}).get("Skenario_1_Server", {}) or {}).get(
        "mean_service_min"
    )
    if proto_mean:
        right.plot(
            grid,
            stats.expon.cdf(grid, loc=0.0, scale=float(proto_mean)),
            color="#ee6c4d",
            linestyle="--",
            label=f"prototype assumption exp(mean={proto_mean:g})",
        )

    right.set_title("Service time: sample vs fitted vs prototype")
    right.set_xlabel("service time (minutes)")
    right.set_ylabel("CDF")
    right.legend(frameon=False, fontsize=8)

    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)


def _plot_concurrency(results: pd.DataFrame, n_servers: int, target: Path) -> dict:
    timeline = concurrency_timeline(results)
    peak = int(timeline["in_system"].max())
    peak_time = float(timeline.loc[timeline["in_system"].idxmax(), "time"])

    figure, axis = plt.subplots(figsize=(10.5, 4.6))
    axis.step(timeline["time"], timeline["in_system"], where="post", color="#3d5a80")
    axis.axhline(n_servers, color="#ee6c4d", linestyle="--", label=f"servers (c={n_servers})")
    axis.axhline(peak, color="#293241", linestyle=":", label=f"peak {peak}")
    axis.set_title(f"Customers in system — peak {peak} at t={peak_time:.1f} min")
    axis.set_xlabel("time since first arrival (minutes)")
    axis.set_ylabel("customers in system")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)

    return {"peak": peak, "peak_time_min": peak_time}


def run_baseline(
    config: dict,
    seed: int | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """Execute the baseline scenario and write artefacts. Returns the summary."""
    dataset_cfg = config.get("dataset") or {}
    simulation_cfg = config.get("simulation") or {}

    data_path = _resolve(ROOT, dataset_cfg.get("path"), DATA_PATH)
    prototype_path = _resolve(ROOT, dataset_cfg.get("prototype_path"), PROTOTYPE_PATH)
    sheet = dataset_cfg.get("sheet", SHEET_NAME)
    target_dir = _resolve(ROOT, str(output_dir) if output_dir else None, DEFAULT_OUTPUT)
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = _count_rows(data_path, sheet)
    cleaned = clean_dataset(load_raw(data_path, sheet))
    data = filter_included(cleaned)
    ia_samples = inter_arrival_samples(data)

    fit = fit_service_distribution(data["duration_min"].to_numpy(dtype=float))
    concurrency = peak_concurrency(data["order_min"].to_numpy(dtype=float), data["service_min"].to_numpy(dtype=float))
    prototype = read_prototype(prototype_path)
    crosscheck = crosscheck_prototype(fit, prototype, data["duration_min"].to_numpy(dtype=float))

    warnings: list[str] = []
    configured = _configured_params(config)
    if configured:
        warnings.extend(_drift_warnings(configured, fit))
        service_params = configured
    else:
        service_params = {
            "dist": fit["dist"],
            "shape": fit["shape"],
            "loc": fit["loc"],
            "scale": fit["scale"],
        }
    service_params = normalise_service_params(service_params)

    run_seed = int(seed if seed is not None else simulation_cfg.get("seed", 20261126))
    n_servers = int(simulation_cfg.get("n_servers", concurrency["peak"]))
    n_customers = int(simulation_cfg.get("n_customers", len(data)))

    results = run_simulation(
        n_servers=n_servers,
        n_customers=n_customers,
        seed=run_seed,
        service_params=service_params,
        ia_samples=ia_samples,
    )
    metrics = summarise_results(results, n_servers)

    csv_path = target_dir / "baseline.csv"
    json_path = target_dir / "summary.json"
    wait_png = target_dir / "wait_time_distribution.png"
    conc_png = target_dir / "system_concurrency.png"

    results.to_csv(csv_path, index=False)
    _plot_wait_distribution(results, fit, prototype, wait_png)
    sim_concurrency = _plot_concurrency(results, n_servers, conc_png)
    metrics["max_in_system_observed"] = sim_concurrency["peak"]

    capacity_note = (
        "n_servers is set from the historical peak concurrency "
        f"({concurrency['peak']} at {concurrency['peak_clock']}); this is a "
        "peak-staffing baseline, so low utilisation and near-zero waiting are "
        f"expected. Stable minimum for this arrival rate is "
        f"{concurrency['min_stable_servers']} servers (offered load "
        f"{concurrency['offered_load']:.2f} erlang)."
    )

    summary = {
        "meta": {
            "project": "restaurant-sim",
            "version": __version__,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seed": run_seed,
            "config_service_params": service_params,
        },
        "dataset": {
            **summarise_dataset(data, ia_samples),
            "raw_rows": raw_rows,
            "rows_after_cleaning": int(len(cleaned)),
            "rows_included": int(len(data)),
            "rows_excluded_by_filter": int(len(cleaned) - len(data)),
            "filter": f"{FILTER_COLUMN} == 1",
            "path": str(data_path),
            "sheet": sheet,
        },
        "fitting": fit,
        "concurrency": {k: v for k, v in concurrency.items() if k != "timeline"},
        "simulation": {
            "configuration": {
                "n_servers": n_servers,
                "n_customers": n_customers,
                "seed": run_seed,
                "service_params": service_params,
                "arrival_model": "empirical bootstrap of inter-arrival times",
            },
            "metrics": metrics,
        },
        "crosscheck": crosscheck,
        "capacity_note": capacity_note,
        "warnings": warnings,
        "outputs": {
            "csv": str(csv_path),
            "summary": str(json_path),
            "wait_plot": str(wait_png),
            "concurrency_plot": str(conc_png),
        },
    }

    json_path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the baseline queue simulation")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to YAML config")
    parser.add_argument("--seed", type=int, default=None, help="override RNG seed")
    parser.add_argument("--output", default=None, help="override output directory")
    args = parser.parse_args(argv)

    summary = run_baseline(load_config(args.config), seed=args.seed, output_dir=args.output)
    metrics = summary["simulation"]["metrics"]
    print(f"baseline written to {summary['outputs']['csv']}")
    print(
        "customers={n_customers} servers={n_servers} mean_wait={mean_wait_min:.3f} min "
        "p95_wait={p95_wait_min:.3f} min waiting={pct_customers_waiting:.1f}% "
        "utilization={utilization:.3f}".format(**metrics)
    )
    for warning in summary["warnings"]:
        print(f"warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())