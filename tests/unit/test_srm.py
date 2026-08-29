"""Unit tests for Sample Ratio Mismatch (SRM) diagnostic."""

import pytest
from stat_runtime.experiment.srm import check_srm


def test_srm_balanced():
    """Verify that equal sample sizes produce non-significant p-value."""
    res = check_srm([5000, 5020])
    assert res["tool"] == "check_srm"
    assert res["status"] == "informational"
    assert res["result"]["p_value"] > 0.05
    assert res["result"]["total_sample_size"] == 10020


def test_srm_imbalanced():
    """Verify that distorted sample sizes (e.g. 6000 vs 4000) trigger small p-value."""
    res = check_srm([6000, 4000])
    assert res["result"]["p_value"] < 1e-10
    assert res["result"]["chi2_stat"] > 100.0


def test_srm_multi_variant():
    """Verify SRM test on 3-variant test."""
    res = check_srm([3333, 3334, 3333], expected_weights=[1, 1, 1], variant_names=["A", "B", "C"])
    assert res["result"]["degrees_of_freedom"] == 2
    assert res["result"]["p_value"] > 0.90
