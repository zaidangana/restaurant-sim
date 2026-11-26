"""Shared fixtures: make ``src`` importable and preload the real dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fitting import fit_service_distribution, peak_concurrency, read_prototype  # noqa: E402
from src.loader import (  # noqa: E402
    clean_dataset,
    filter_included,
    inter_arrival_samples,
    load_raw,
)


@pytest.fixture(scope="session")
def raw_frame():
    return load_raw()


@pytest.fixture(scope="session")
def cleaned_frame(raw_frame):
    return clean_dataset(raw_frame)


@pytest.fixture(scope="session")
def dataset(cleaned_frame):
    return filter_included(cleaned_frame)


@pytest.fixture(scope="session")
def ia_samples(dataset):
    return inter_arrival_samples(dataset)


@pytest.fixture(scope="session")
def fit(dataset):
    return fit_service_distribution(dataset["duration_min"].to_numpy(dtype=float))


@pytest.fixture(scope="session")
def concurrency(dataset):
    return peak_concurrency(
        dataset["order_min"].to_numpy(dtype=float),
        dataset["service_min"].to_numpy(dtype=float),
    )


@pytest.fixture(scope="session")
def prototype():
    return read_prototype()


@pytest.fixture(scope="session")
def service_params(fit):
    return {"dist": fit["dist"], "shape": fit["shape"], "loc": fit["loc"], "scale": fit["scale"]}