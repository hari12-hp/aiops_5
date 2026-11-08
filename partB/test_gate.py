from copy import deepcopy

import pytest

from partB.eta_mlflow import decide

PROD = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 14.0, "p95_ms": 2.0}
CAND = {"mae": 9.0, "mae_rush": 11.0, "mae_rain": 13.0, "p95_ms": 3.0}


def test_all_criteria_pass():
    result = decide(PROD, CAND)
    assert result["promote"] is True
    assert len(result["criteria"]) == 4 and all(result["criteria"].values())


@pytest.mark.parametrize("value,passes", [(9.69999, True), (9.7, True), (9.70001, False)])
def test_relative_gain_boundary(value, passes):
    result = decide(PROD, dict(CAND, mae=value))
    assert result["criteria"]["overall_mae"] is passes
    assert result["promote"] is passes


@pytest.mark.parametrize("value,passes", [(9.99999, True), (10, True), (10.00001, False)])
def test_latency_boundary(value, passes):
    assert decide(PROD, dict(CAND, p95_ms=value))["promote"] is passes


@pytest.mark.parametrize("metric,criterion", [("mae_rush", "rush_slice"), ("mae_rain", "rain_slice")])
@pytest.mark.parametrize("offset,passes", [(-.00001, True), (0, True), (.00001, False)])
def test_slice_boundary(metric, criterion, offset, passes):
    candidate = dict(CAND, **{metric: PROD[metric] * 1.05 + offset})
    result = decide(PROD, candidate)
    assert result["criteria"][criterion] is passes
    assert result["promote"] is passes


def test_stricter_gain_blocks_promotion():
    assert decide(PROD, CAND, min_rel_gain=.60)["promote"] is False


def test_zero_error_baseline():
    prod = dict(PROD, mae=0, mae_rush=0)
    assert decide(prod, dict(CAND, mae=0, mae_rush=0))["promote"] is True
    assert decide(prod, dict(CAND, mae=.001, mae_rush=0))["promote"] is False
    assert decide(prod, dict(CAND, mae=0, mae_rush=.001))["promote"] is False


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, None])
def test_invalid_metric_fails_closed(bad):
    assert decide(PROD, dict(CAND, mae=bad))["promote"] is False


def test_missing_metric_fails_closed():
    assert decide(PROD, {})["promote"] is False


def test_does_not_mutate_inputs():
    prod, cand = deepcopy(PROD), deepcopy(CAND)
    decide(prod, cand)
    assert prod == PROD and cand == CAND


@pytest.mark.parametrize("kwargs", [{"min_rel_gain": -1}, {"min_rel_gain": 1.1},
                                    {"max_p95_ms": -1}, {"max_slice_regression": float("nan")}])
def test_bad_thresholds(kwargs):
    with pytest.raises(ValueError):
        decide(PROD, CAND, **kwargs)
