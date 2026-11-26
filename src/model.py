"""SimPy model of the canteen service queue (M/G/c, FCFS)."""

from __future__ import annotations

import heapq

import numpy as np
import pandas as pd
import simpy
from scipy import stats

RESULT_COLUMNS = [
    "customer_id",
    "arrival_time",
    "wait_time",
    "service_time",
    "departure_time",
    "server_id",
]

DIST_ALIASES = {"a": "shape", "s": "shape", "c": "shape", "scale": "scale", "loc": "loc"}

MIN_SERVICE_MIN = 1e-9


def normalise_service_params(service_params: dict) -> dict:
    """Return ``{"dist", "shape", "loc", "scale"}`` from a loose config dict."""
    if not isinstance(service_params, dict):
        raise TypeError("service_params must be a dict")
    dist = str(service_params.get("dist", "")).lower()
    if dist not in {"gamma", "lognorm", "weibull_min", "expon"}:
        raise ValueError(f"unsupported service distribution: {dist!r}")

    clean = {"dist": dist, "loc": float(service_params.get("loc", 0.0))}
    if dist == "expon":
        clean["shape"] = None
        clean["scale"] = float(service_params["scale"])
        return clean

    shape = service_params.get("shape")
    if shape is None:
        for alias, target in DIST_ALIASES.items():
            if target == "shape" and alias in service_params:
                shape = service_params[alias]
                break
    if shape is None:
        raise ValueError(f"missing shape parameter for distribution {dist!r}")
    clean["shape"] = float(shape)
    clean["scale"] = float(service_params["scale"])
    if clean["shape"] <= 0 or clean["scale"] <= 0:
        raise ValueError("shape and scale must be positive")
    return clean


def _draw_service_times(rng: np.random.Generator, params: dict, size: int) -> np.ndarray:
    """Draw positive service times from the configured distribution."""
    dist = params["dist"]
    if dist == "expon":
        draws = stats.expon.rvs(
            loc=params["loc"], scale=params["scale"], size=size, random_state=rng
        )
    else:
        draws = getattr(stats, dist).rvs(
            params["shape"],
            loc=params["loc"],
            scale=params["scale"],
            size=size,
            random_state=rng,
        )
    return np.clip(np.asarray(draws, dtype=float), MIN_SERVICE_MIN, None)


def bootstrap_arrivals(
    ia_samples: np.ndarray, n_customers: int, rng: np.random.Generator
) -> np.ndarray:
    """Empirical-bootstrap arrival epochs starting at ``t = 0``."""
    samples = np.asarray(ia_samples, dtype=float)
    if samples.size == 0:
        raise ValueError("ia_samples must not be empty")
    if np.any(samples < 0):
        raise ValueError("ia_samples must be non-negative")
    if n_customers <= 0:
        raise ValueError("n_customers must be positive")
    gaps = rng.choice(samples, size=max(n_customers - 1, 0), replace=True)
    return np.concatenate([[0.0], np.cumsum(gaps)])


def run_simulation(
    n_servers: int,
    n_customers: int,
    seed: int,
    service_params: dict,
    ia_samples: np.ndarray,
) -> pd.DataFrame:
    """Run one FCFS M/G/c replication and return one row per customer.

    Columns: ``customer_id, arrival_time, wait_time, service_time,
    departure_time, server_id`` all in minutes from the start of the run.
    """
    if int(n_servers) < 1:
        raise ValueError("n_servers must be >= 1")
    if int(n_customers) < 1:
        raise ValueError("n_customers must be >= 1")

    params = normalise_service_params(service_params)
    rng = np.random.default_rng(seed)

    arrivals = bootstrap_arrivals(ia_samples, int(n_customers), rng)
    service_times = _draw_service_times(rng, params, int(n_customers))

    environment = simpy.Environment()
    pool = simpy.Resource(environment, capacity=int(n_servers))
    free_servers = list(range(1, int(n_servers) + 1))
    heapq.heapify(free_servers)
    records: list[dict] = []

    def customer(customer_id: int, arrival_time: float, service_time: float):
        yield environment.timeout(max(arrival_time - environment.now, 0.0))
        arrived = environment.now
        with pool.request() as request:
            yield request
            server_id = heapq.heappop(free_servers)
            started = environment.now
            yield environment.timeout(service_time)
            departed = environment.now
            heapq.heappush(free_servers, server_id)
        records.append(
            {
                "customer_id": customer_id,
                "arrival_time": arrived,
                "wait_time": started - arrived,
                "service_time": service_time,
                "departure_time": departed,
                "server_id": server_id,
            }
        )

    for index in range(int(n_customers)):
        environment.process(customer(index, float(arrivals[index]), float(service_times[index])))

    environment.run()

    results = pd.DataFrame.from_records(records, columns=RESULT_COLUMNS)
    results = results.sort_values("customer_id", kind="mergesort").reset_index(drop=True)
    results["customer_id"] = results["customer_id"].astype(int)
    results["server_id"] = results["server_id"].astype(int)
    for column in RESULT_COLUMNS[1:5]:
        results[column] = results[column].astype(float)
    return results


def concurrency_timeline(results: pd.DataFrame) -> pd.DataFrame:
    """Number of customers present over time (departures before arrivals)."""
    events: list[tuple[float, int]] = []
    for start, end in zip(results["arrival_time"], results["departure_time"]):
        events.append((float(start), 1))
        events.append((float(end), -1))
    events.sort(key=lambda item: (item[0], item[1]))

    current = 0
    rows = []
    for timestamp, delta in events:
        current += delta
        rows.append({"time": timestamp, "in_system": current})
    return pd.DataFrame(rows)


def summarise_results(results: pd.DataFrame, n_servers: int) -> dict:
    """Queue metrics for one replication."""
    wait = results["wait_time"].to_numpy(dtype=float)
    service = results["service_time"].to_numpy(dtype=float)
    makespan = float(results["departure_time"].max())
    busy = float(service.sum())
    utilization = busy / (int(n_servers) * makespan) if makespan > 0 else float("nan")
    horizon = makespan if makespan > 0 else 1.0
    return {
        "n_customers": int(len(results)),
        "n_servers": int(n_servers),
        "mean_wait_min": float(wait.mean()),
        "median_wait_min": float(np.median(wait)),
        "p95_wait_min": float(np.percentile(wait, 95)),
        "max_wait_min": float(wait.max()),
        "pct_customers_waiting": float(np.mean(wait > 1e-9) * 100.0),
        "mean_service_min": float(service.mean()),
        "sd_service_min": float(service.std(ddof=1)) if service.size > 1 else 0.0,
        "makespan_min": makespan,
        "throughput_per_hour": float(len(results) / horizon * 60.0),
        "utilization": float(utilization),
        "busy_server_minutes": busy,
        "avg_in_system": float(np.mean([c for c in concurrency_timeline(results)["in_system"]])),
        "max_in_system": int(concurrency_timeline(results)["in_system"].max()),
    }