"""Loader: real workbook structure, filtering, time parsing, inter-arrival."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from src.loader import (
    FILTER_COLUMN,
    DatasetError,
    _to_minutes,
    clean_dataset,
    filter_included,
    inter_arrival_samples,
    load_dataset,
    load_raw,
)


def test_raw_workbook_shape(raw_frame):
    assert raw_frame.shape == (173, 21)
    assert "retro_data"  # documented sheet name
    for column in ("anketno", "ordertime", "servicetime", FILTER_COLUMN):
        assert column in raw_frame.columns


def test_filter_counts(cleaned_frame, dataset):
    assert len(cleaned_frame) == 173
    assert len(dataset) == 134
    assert int((cleaned_frame[FILTER_COLUMN] != 1).sum()) == 39
    assert set(dataset[FILTER_COLUMN].unique()) == {1}


def test_time_parsing_boundaries(dataset):
    assert dataset["order_min"].min() == pytest.approx(11 * 60 + 32)
    assert dataset["order_min"].max() == pytest.approx(13 * 60 + 27)
    assert dataset["service_min"].max() == pytest.approx(13 * 60 + 42)
    assert (dataset["service_min"] >= dataset["order_min"]).all()


def test_duration_matches_spreadsheet(dataset):
    """duration_min must reproduce the workbook's own durmin column."""
    assert np.allclose(
        dataset["duration_min"].to_numpy(dtype=float),
        dataset["durmin"].to_numpy(dtype=float),
        atol=1e-9,
    )
    assert dataset["duration_min"].min() >= 0


def test_inter_arrival_consistency(dataset, ia_samples):
    span = dataset["order_min"].max() - dataset["order_min"].min()
    assert ia_samples.size == len(dataset) - 1
    assert ia_samples.sum() == pytest.approx(span)
    assert ia_samples.mean() == pytest.approx(span / 133)
    assert (ia_samples >= 0).all()
    assert int((ia_samples == 0).sum()) == 88


def test_filter_recomputes_gaps(cleaned_frame):
    """Excluded rows must not leak into the gaps of the filtered series."""
    filtered = filter_included(cleaned_frame)
    assert filtered.loc[0, "inter_arrival_min"] == 0.0
    assert np.isclose(filtered["inter_arrival_min"].sum(), filtered["order_min"].max() - filtered["order_min"].min())


def test_load_dataset_contract():
    frame, ia = load_dataset()
    assert len(frame) == 134
    assert isinstance(ia, np.ndarray) and ia.size == 133


@pytest.mark.parametrize(
    "value,expected",
    [
        (dt.time(11, 45), 705.0),
        (dt.time(12, 0, 30), 720.5),
        (dt.datetime(2026, 11, 26, 13, 27), 807.0),
        ("11:45", 705.0),
        ("11:45:00", 705.0),
        ("13:27:30", 807.5),
        (0.5, 720.0),
        (705, 705.0),
        (None, math.nan),
        ("#NULL!", math.nan),
        ("", math.nan),
        ("bukan jam", math.nan),
    ],
)
def test_to_minutes_accepts_real_world_encodings(value, expected):
    parsed = _to_minutes(value)
    if math.isnan(expected):
        assert math.isnan(parsed)
    else:
        assert parsed == pytest.approx(expected)


def test_clean_drops_null_tokens():
    frame = pd.DataFrame(
        {
            "anketno": [1, 2, 3],
            "ordertime": ["12:00", "#NULL!", "12:10"],
            "servicetime": ["12:20", "12:30", None],
            "filter_$": [1, 1, 1],
        }
    )
    cleaned = clean_dataset(frame)
    assert cleaned["anketno"].tolist() == [1]
    assert cleaned.loc[0, "duration_min"] == pytest.approx(20.0)


def test_clean_drops_negative_duration():
    frame = pd.DataFrame(
        {
            "anketno": [1],
            "ordertime": ["13:00"],
            "servicetime": ["12:00"],
            "filter_$": [1],
        }
    )
    with pytest.raises(DatasetError):
        clean_dataset(frame)


def test_missing_file_raises():
    with pytest.raises(DatasetError):
        load_raw("data/tidak-ada.xlsx")


def test_missing_sheet_raises():
    with pytest.raises(DatasetError):
        load_raw("data/data.xlsx", sheet="sheet_hantu")


def test_filter_rejects_empty_result():
    frame = pd.DataFrame(
        {
            "anketno": [1],
            "ordertime": ["12:00"],
            "servicetime": ["12:10"],
            "order_min": [720.0],
            "service_min": [730.0],
            "duration_min": [10.0],
            "inter_arrival_min": [0.0],
            "filter_$": [0],
        }
    )
    with pytest.raises(DatasetError):
        filter_included(frame)