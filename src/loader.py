"""Load and clean the canteen survey dataset.

The raw workbook is treated as read-only: every transformation happens in
memory. Time columns may arrive as ``datetime.time`` objects (normal for
``pandas.read_excel``), as strings such as ``"11:45"``, or as a fraction of a
day; all of them are normalised to minutes since midnight.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "data.xlsx"
PROTOTYPE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "Prototipe_Spreadsheet_Antrean_Orang3.xlsx"
)

SHEET_NAME = "retro_data"
FILTER_COLUMN = "filter_$"
FILTER_VALUE = 1
TIME_COLUMNS = ("ordertime", "servicetime")
REQUIRED_COLUMNS = ("anketno", "ordertime", "servicetime", FILTER_COLUMN)

NULL_TOKENS = {"", "-", "--", "NA", "N/A", "#N/A", "#NULL!", "NULL", "NONE", "NAN"}

CLOCK_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?$")

CLEAN_COLUMNS = (
    "anketno",
    "ordertime",
    "servicetime",
    "order_min",
    "service_min",
    "duration_min",
    "inter_arrival_min",
    FILTER_COLUMN,
)


class DatasetError(ValueError):
    """Raised when the workbook is missing required structure or is unusable."""


def _to_minutes(value: object) -> float:
    """Convert one time-like value to minutes since midnight (NaN if invalid)."""
    if value is None:
        return math.nan
    if isinstance(value, pd.Timestamp):
        return (
            value.hour * 60
            + value.minute
            + value.second / 60
            + value.microsecond / 60_000_000
        )
    if isinstance(value, dt.datetime):
        return (
            value.hour * 60
            + value.minute
            + value.second / 60
            + value.microsecond / 60_000_000
        )
    if isinstance(value, dt.time):
        return (
            value.hour * 60
            + value.minute
            + value.second / 60
            + value.microsecond / 60_000_000
        )
    if isinstance(value, dt.timedelta):
        return value.total_seconds() / 60.0
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, bool):
        return math.nan
    if isinstance(value, (int, float)):
        if math.isnan(value):
            return math.nan
        if 0.0 <= value < 1.0:  # spreadsheet fraction of a day
            return value * 1440.0
        return float(value)
    text = str(value).strip()
    if text.upper() in NULL_TOKENS:
        return math.nan
    match = CLOCK_RE.match(text)
    if match:
        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3) or 0.0)
        return hours * 60 + minutes + seconds / 60
    return math.nan


def load_raw(path: str | Path | None = None, sheet: str = SHEET_NAME) -> pd.DataFrame:
    """Read the raw sheet without any filtering."""
    resolved = Path(path) if path is not None else DATA_PATH
    if not resolved.exists():
        raise DatasetError(f"dataset not found: {resolved}")
    try:
        frame = pd.read_excel(resolved, sheet_name=sheet)
    except ValueError as exc:  # sheet missing
        raise DatasetError(f"sheet '{sheet}' not found in {resolved}") from exc
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise DatasetError(f"missing required columns: {missing}")
    return frame


def clean_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise times, drop unusable rows, sort, and derive durations."""
    frame = raw.copy()
    frame["order_min"] = frame["ordertime"].map(_to_minutes)
    frame["service_min"] = frame["servicetime"].map(_to_minutes)
    frame = frame.dropna(subset=["order_min", "service_min"]).copy()
    frame["duration_min"] = frame["service_min"] - frame["order_min"]
    frame = frame[frame["duration_min"] >= 0].copy()
    if frame.empty:
        raise DatasetError("no usable rows after time parsing")
    frame = frame.sort_values(["order_min", "anketno"], kind="mergesort")
    frame["inter_arrival_min"] = frame["order_min"].diff().fillna(0.0)
    frame = frame.reset_index(drop=True)
    frame["anketno"] = frame["anketno"].astype(int)
    return frame


def filter_included(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows with ``filter_$ == 1`` and rebuild inter-arrival gaps.

    Gaps are recomputed after filtering: otherwise the interval across an
    excluded row would be lost (or double counted).
    """
    if FILTER_COLUMN not in frame.columns:
        raise DatasetError(f"missing filter column '{FILTER_COLUMN}'")
    mask = pd.to_numeric(frame[FILTER_COLUMN], errors="coerce") == FILTER_VALUE
    kept = frame.loc[mask].copy()
    if kept.empty:
        raise DatasetError("filter removed every row")
    kept = kept.sort_values(["order_min", "anketno"], kind="mergesort")
    kept["inter_arrival_min"] = kept["order_min"].diff().fillna(0.0)
    return kept.reset_index(drop=True)


def inter_arrival_samples(frame: pd.DataFrame) -> np.ndarray:
    """Inter-arrival minutes between consecutive orders (first row dropped)."""
    values = frame["inter_arrival_min"].to_numpy(dtype=float)
    if values.size < 2:
        raise DatasetError("need at least two rows to derive inter-arrival times")
    return values[1:].copy()


def load_dataset(
    path: str | Path | None = None, sheet: str = SHEET_NAME
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load, clean, filter and return ``(clean_frame, inter_arrival_samples)``."""
    cleaned = filter_included(clean_dataset(load_raw(path, sheet)))
    return cleaned, inter_arrival_samples(cleaned)


def summarise_dataset(frame: pd.DataFrame, ia_samples: np.ndarray) -> dict:
    """Small JSON-friendly description of the cleaned dataset."""
    return {
        "n_records": int(len(frame)),
        "first_order_min": float(frame["order_min"].min()),
        "last_order_min": float(frame["order_min"].max()),
        "last_service_min": float(frame["service_min"].max()),
        "span_order_min": float(frame["order_min"].max() - frame["order_min"].min()),
        "n_inter_arrivals": int(ia_samples.size),
        "mean_inter_arrival_min": float(np.mean(ia_samples)),
        "median_inter_arrival_min": float(np.median(ia_samples)),
        "zero_inter_arrival_share": float(np.mean(ia_samples == 0)),
        "mean_duration_min": float(frame["duration_min"].mean()),
        "sd_duration_min": float(frame["duration_min"].std(ddof=1)),
        "min_duration_min": float(frame["duration_min"].min()),
        "max_duration_min": float(frame["duration_min"].max()),
    }


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    data, ia = load_dataset()
    print(f"rows loaded: {len(data)}")
    print(f"inter-arrival samples: {ia.size} (mean {ia.mean():.4f} min)")
    print(data[CLEAN_COLUMNS].head(10).to_string(index=False))