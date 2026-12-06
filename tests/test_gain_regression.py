"""Tests for the raw gain regression and its late-timepoint leakage guard (T30)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ecri import evaluate, split
from ecri.gain_regression import (
    assert_no_late_timepoint_leakage,
    build_gain_target,
    evaluate_gain_regression,
    load_gain_target,
)

TARGET = "RMwidRS_target"


def _synthetic_longitudinal(n_students: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for sid in range(1, n_students + 1):
        t0 = 100.0 + rng.normal(0, 10)
        t05 = t0 + 14.0 + rng.normal(0, 4)
        t1 = t0 + (32.0 if sid % 2 == 0 else 18.0) + rng.normal(0, 3)
        for t_val, score in ((0.0, t0), (0.5, t05), (1.0, t1)):
            rows.append({"StuID": sid, "t": t_val, "RMwidRS": score})
    return pd.DataFrame(rows)


def test_build_gain_target_and_load(tmp_path: Path) -> None:
    longitudinal = _synthetic_longitudinal(20)
    analysis = pd.DataFrame({"StuID": list(range(1, 21)), "f0": np.arange(20, dtype=float)})
    gain = build_gain_target(analysis, longitudinal)
    assert gain.name == "RMwidRS_gain"
    assert len(gain) == 20

    csv_path = tmp_path / "ECRIRawData.csv"
    longitudinal.to_csv(csv_path, index=False)
    loaded = load_gain_target(analysis, longitudinal_path=csv_path)
    pd.testing.assert_series_equal(gain, loaded)


def _baseline(longitudinal: pd.DataFrame) -> pd.DataFrame:
    return longitudinal.loc[longitudinal["t"] == 0, ["StuID", "RMwidRS"]].reset_index(drop=True)


def test_baseline_features_pass_the_guard() -> None:
    longitudinal = _synthetic_longitudinal()
    baseline = _baseline(longitudinal)
    assert_no_late_timepoint_leakage(baseline[["RMwidRS"]], baseline["StuID"], longitudinal)


def test_a_leaky_name_is_refused() -> None:
    longitudinal = _synthetic_longitudinal()
    baseline = _baseline(longitudinal).assign(**{"RMwidRS_t1": 1.0})
    with pytest.raises(ValueError, match="RMwidRS_t1"):
        assert_no_late_timepoint_leakage(baseline, baseline["StuID"], longitudinal)


def test_a_late_score_under_an_innocent_name_is_refused() -> None:
    longitudinal = _synthetic_longitudinal()
    baseline = _baseline(longitudinal)
    late = longitudinal[longitudinal["t"] == 1].set_index("StuID")["RMwidRS"]
    copied = baseline.assign(reading=baseline["StuID"].map(late))
    with pytest.raises(ValueError, match="reading copies RMwidRS at t=1"):
        assert_no_late_timepoint_leakage(copied, copied["StuID"], longitudinal)


def test_a_copied_gain_is_refused() -> None:
    longitudinal = _synthetic_longitudinal()
    baseline = _baseline(longitudinal)
    copied = baseline.assign(progress=build_gain_target(baseline, longitudinal).to_numpy())
    with pytest.raises(ValueError, match="progress copies RMwidRS gain to t=1"):
        assert_no_late_timepoint_leakage(copied, copied["StuID"], longitudinal)


def _consistent_gain(frame: pd.DataFrame, seed: int = 3) -> pd.Series:
    """A gain that reproduces the label at 27 and carries a little signal."""
    rng = np.random.default_rng(seed)
    y = frame[TARGET].to_numpy()
    distance = rng.exponential(6.0, len(frame)) + 0.5
    return pd.Series(np.where(y == 1, 27 + distance, 27 - distance), index=frame.index)


def test_gain_regression_shares_the_model_comparison_folds(prepared) -> None:
    gain = _consistent_gain(prepared)
    result = evaluate_gain_regression(prepared, gain, TARGET, repeats=2, n_boot=50, seed=11)
    reference, _ = evaluate.run_models(prepared, TARGET, ["logistic"], repeats=2, seed=11)
    assert np.array_equal(result.classifier.oof_scores, reference["logistic"].oof_scores)

    scores = result.regressor.oof_scores
    assert scores.shape == result.predicted_gain.shape == (2, len(prepared))
    assert ((scores >= 0) & (scores <= 1)).all()
    y = prepared[TARGET].to_numpy()
    at_cut = ((result.predicted_gain >= 27) == y).mean(axis=1)
    assert result.regressor.mean("accuracy") == pytest.approx(at_cut.mean())
    for metric in ("rmse", "mae", "r2"):
        assert np.isfinite(result.mean(metric)) and result.sd(metric) >= 0
    delta, low, high = result.ridge_minus_logistic()
    c = result.comparison
    assert {c.better, c.worse} == {"ridge_gain", "logistic"}
    assert low <= delta <= high
    ridge, logistic = result.regressor.mean_scores, result.classifier.mean_scores
    assert delta == pytest.approx(roc_auc_score(y, ridge) - roc_auc_score(y, logistic))


def test_gain_regression_refuses_a_cut_that_misses_the_label(prepared) -> None:
    gain = _consistent_gain(prepared)
    with pytest.raises(ValueError, match="does not reproduce"):
        evaluate_gain_regression(prepared, gain, TARGET, repeats=1, threshold=20.0)


def test_gain_regression_refuses_missing_gains(prepared) -> None:
    gain = _consistent_gain(prepared)
    gain.iloc[:3] = np.nan
    with pytest.raises(ValueError, match="no raw gain for 3"):
        evaluate_gain_regression(prepared, gain, TARGET, repeats=1)


def test_the_real_feature_matrix_passes_the_guard(prepared) -> None:
    X, _, _ = split.features_and_target(prepared, TARGET)
    longitudinal = pd.DataFrame(
        {
            "StuID": np.repeat(prepared["StuID"].to_numpy(), 2),
            "t": np.tile([0.0, 1.0], len(prepared)),
            "RMwidRS": np.ravel(
                np.column_stack(
                    [prepared["RMwidRS"].to_numpy(), prepared["RMwidRS"].to_numpy() + 30.0]
                )
            ),
        }
    )
    assert_no_late_timepoint_leakage(X, prepared["StuID"], longitudinal)
