"""Unit tests for time-series trend analysis and structural break detection."""

import numpy as np
import pandas as pd
import pytest

from stat_runtime.causal.time_series import analyze_trend, detect_structural_breaks


def test_analyze_trend_increasing():
    """Verify linear trend detection on upward trending time series."""
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    y = np.linspace(10, 50, 30) + np.random.normal(0, 0.5, 30)
    df = pd.DataFrame({"date": dates, "revenue": y})

    res = analyze_trend(df, outcome_col="revenue", time_col="date")
    assert res["tool"] == "analyze_trend"
    assert res["result"]["trend_direction"] == "increasing"
    assert res["result"]["trend_slope"] > 0
    assert res["result"]["trend_p_value"] < 0.01


def test_analyze_trend_flat():
    """Verify flat trend detection on noisy stationary data."""
    dates = pd.date_range("2026-01-01", periods=50, freq="D")
    y = 100.0 + np.random.normal(0, 1.0, 50)
    df = pd.DataFrame({"date": dates, "revenue": y})

    res = analyze_trend(df, outcome_col="revenue", time_col="date")
    assert res["result"]["trend_direction"] == "flat"


def test_detect_structural_breaks():
    """Verify change point / structural break detection."""
    # First 25 points mean=100, next 25 points mean=60 (drop)
    y1 = np.random.normal(100, 2, 25)
    y2 = np.random.normal(60, 2, 25)
    y = np.concatenate([y1, y2])
    dates = pd.date_range("2026-01-01", periods=50, freq="D")
    df = pd.DataFrame({"date": dates, "revenue": y})

    res = detect_structural_breaks(df, outcome_col="revenue", time_col="date", min_segment_size=10)
    assert res["tool"] == "detect_structural_breaks"
    assert res["result"]["n_breaks_detected"] >= 1
    brk = res["result"]["breaks"][0]
    # Break index should be close to 25
    assert 20 <= brk["index"] <= 30
    assert brk["shift"] < -30
