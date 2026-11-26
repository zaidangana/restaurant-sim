"""Distribution fitting, peak-concurrency analysis, and prototype cross-check."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

from src.loader import PROTOTYPE_PATH

# Candidate service-time distributions: name -> (scipy dist, number of free params)
CANDIDATES = {
    "gamma": (stats.gamma, 2),
    "lognorm": (stats.lognorm, 2),
    "weibull_min": (stats.weibull_min, 2),
    "expon": (stats.expon, 1),
}

SHAPE_PARAM_NAMES = {"gamma": "a", "lognorm": "s", "weibull_min": "c", "expon": None}


def _minutes_to_clock(minutes: float) -> str:
    """Format minutes since midnight as ``HH:MM``."""
    total = int(round(float(minutes)))
    return f"{total // 60:02d}:{total % 60:02d}"


def fit_service_distribution(durations: np.ndarray) -> dict:
    """Fit Gamma/Lognormal (plus reference fits) and select the best by KS.

    ``floc=0`` is used everywhere: a negative service time is meaningless and a
    free location parameter would waste a degree of freedom on bounded data.
    """
    sample = np.asarray(durations, dtype=float)
    sample = sample[np.isfinite(sample)]
    if sample.size < 5:
        raise ValueError("need at least 5 observations to fit a distribution")

    candidates: dict[str, dict] = {}
    for name, (dist, k) in CANDIDATES.items():
        params = dist.fit(sample, floc=0)
        ks = stats.kstest(sample, dist.cdf, args=params)
        loglik = float(np.sum(dist.logpdf(sample, *params)))
        entry = {
            "dist": name,
            "params": [float(p) for p in params],
            "loglik": loglik,
            "aic": float(-2.0 * loglik + 2.0 * k),
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
        }
        if name == "expon":
            entry.update({"loc": 0.0, "scale": float(params[1])})
        else:
            entry.update(
                {"shape": float(params[0]), "loc": 0.0, "scale": float(params[2])}
            )
        candidates[name] = entry

    best_name = min(
        candidates, key=lambda n: (candidates[n]["ks_statistic"], candidates[n]["aic"])
    )
    best = candidates[best_name]
    return {
        "n": int(sample.size),
        "mean": float(sample.mean()),
        "std": float(sample.std(ddof=1)),
        "min": float(sample.min()),
        "median": float(np.median(sample)),
        "max": float(sample.max()),
        "best": best_name,
        "dist": best_name,
        "shape": best.get("shape"),
        "loc": 0.0,
        "scale": best["scale"],
        "ks_statistic": best["ks_statistic"],
        "ks_pvalue": best["ks_pvalue"],
        "aic": best["aic"],
        "candidates": candidates,
    }


def peak_concurrency(order_min: np.ndarray, service_min: np.ndarray) -> dict:
    """Maximum number of customers present at once on ``[order, service)``.

    Departures are processed before arrivals at equal timestamps, matching the
    half-open interval convention: a customer leaving at ``t`` is no longer in
    the system at ``t``.
    """
    orders = np.asarray(order_min, dtype=float)
    services = np.asarray(service_min, dtype=float)
    if orders.size == 0 or orders.size != services.size:
        raise ValueError("order_min and service_min must be non-empty and aligned")

    events: list[tuple[float, int]] = []
    for start, end in zip(orders, services):
        events.append((float(start), 1))
        events.append((float(end), -1))
    events.sort(key=lambda item: (item[0], item[1]))

    current = 0
    peak = 0
    peak_time = float(orders.min())
    timeline: list[list[float]] = []
    for timestamp, delta in events:
        current += delta
        if current > peak:
            peak = current
            peak_time = timestamp
        timeline.append([timestamp, current])

    first = float(orders.min())
    last_order = float(orders.max())
    span = max(last_order - first, 1e-9)
    mean_service = float(np.mean(services - orders))
    offered_load = float(len(orders) * mean_service / span)

    times = [t for t, _ in timeline]
    counts = [c for _, c in timeline]
    if len(times) > 1 and times[-1] > times[0]:
        area = sum(counts[i] * (times[i + 1] - times[i]) for i in range(len(times) - 1))
        average = float(area / (times[-1] - times[0]))
    else:
        average = float(peak)

    return {
        "n_intervals": int(len(orders)),
        "peak": int(peak),
        "peak_time_min": peak_time,
        "peak_clock": _minutes_to_clock(peak_time),
        "average": average,
        "horizon_min": float(max(services.max(), last_order) - first),
        "offered_load": offered_load,
        "min_stable_servers": int(math.ceil(offered_load) + 1),
        "timeline": timeline,
    }


def _column_values(sheet, column: str, start_row: int) -> list[object]:
    letters = {c: i + 1 for i, c in enumerate("ABCDEFGHIJKLMNOP")}
    values = []
    for row in sheet.iter_rows(
        min_row=start_row, max_col=letters[column], values_only=True
    ):
        values.append(row[letters[column] - 1])
    return values


def read_prototype(path: str | Path | None = None) -> dict:
    """Read assumptions and per-scenario inputs from the Anggota 3 prototype."""
    resolved = Path(path) if path is not None else PROTOTYPE_PATH
    if not resolved.exists():
        return {"found": False, "path": str(resolved)}

    from openpyxl import load_workbook

    workbook = load_workbook(resolved, data_only=True)
    notes: dict[str, str] = {}
    if "Petunjuk" in workbook.sheetnames:
        for key, value, *_ in workbook["Petunjuk"].iter_rows(
            min_row=1, max_col=2, values_only=True
        ):
            if key and value is not None:
                notes[str(key).strip()] = str(value).strip()

    scenarios: dict[str, dict] = {}
    for name in workbook.sheetnames:
        match = re.fullmatch(r"Skenario_(\d+)_Server", name)
        if not match:
            continue
        sheet = workbook[name]
        mean_service = sheet["B3"].value
        arrivals = [
            v
            for v in _column_values(sheet, "C", 6)
            if isinstance(v, (int, float))
        ]
        uniforms = [
            v for v in _column_values(sheet, "D", 6) if isinstance(v, (int, float))
        ]
        scenarios[name] = {
            "n_servers": int(match.group(1)),
            "mean_service_min": float(mean_service)
            if isinstance(mean_service, (int, float))
            else None,
            "n_rows": len(uniforms),
            "first_arrival_min": float(min(arrivals)) if arrivals else None,
            "last_arrival_min": float(max(arrivals)) if arrivals else None,
            "u_sample": [float(v) for v in uniforms[:5]],
        }

    seed = None
    for text in notes.values():
        match = re.search(r"seed\s*(\d+)", text, flags=re.IGNORECASE)
        if match:
            seed = int(match.group(1))
            break

    return {
        "found": True,
        "path": str(resolved),
        "sheets": list(workbook.sheetnames),
        "notes": notes,
        "seed": seed,
        "scenarios": scenarios,
        "uses_filter": False,
    }


def crosscheck_prototype(
    fit: dict, prototype: dict, durations: np.ndarray | None = None
) -> dict:
    """Compare fitted parameters against the prototype's stated assumptions.

    When ``durations`` is supplied, the empirical sample is tested against the
    prototype's exponential assumption via a KS statistic.
    """
    if not prototype.get("found", False):
        return {"available": False, "reason": "prototype workbook not found"}

    scenarios = prototype.get("scenarios", {})
    first = scenarios.get("Skenario_1_Server", {})
    proto_mean = first.get("mean_service_min")
    proto_rows = first.get("n_rows")
    fitted_mean = fit["mean"]

    ks_vs_prototype = None
    if proto_mean and durations is not None and len(durations) > 0:
        ks_vs_prototype = float(
            stats.kstest(
                np.asarray(durations, dtype=float),
                stats.expon.cdf,
                args=(0.0, float(proto_mean)),
            ).statistic
        )

    flags: list[str] = []
    if proto_mean is not None and proto_mean > 0:
        ratio = fitted_mean / float(proto_mean)
        if abs(ratio - 1.0) > 0.25:
            flags.append(
                f"prototype assumes mean service {proto_mean:.2f} min; data fits "
                f"{fitted_mean:.2f} min (ratio {ratio:.2f})"
            )
    else:
        ratio = None
    if proto_rows is not None and proto_rows != fit["n"]:
        flags.append(
            f"prototype uses {proto_rows} rows (unfiltered); baseline uses "
            f"{fit['n']} rows (filter_$ == 1)"
        )
    if prototype.get("seed") is not None:
        flags.append(
            f"prototype fixed seed {prototype['seed']} is reused for the baseline"
        )

    return {
        "available": True,
        "prototype_path": prototype.get("path"),
        "prototype_mean_service_min": proto_mean,
        "prototype_distribution": "exponential (explicit assumption, not measured)",
        "prototype_rows": proto_rows,
        "prototype_seed": prototype.get("seed"),
        "prototype_uses_filter": prototype.get("uses_filter", False),
        "fitted_mean_service_min": fitted_mean,
        "fitted_distribution": fit["dist"],
        "mean_ratio_fitted_over_prototype": ratio,
        "ks_data_vs_prototype_expon": ks_vs_prototype,
        "flags": flags,
    }
