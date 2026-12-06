"""Regression on the raw Woodcock gain (T30).

The label is `gain >= cut` (F1), which throws away how far each student lands
from the cut. This module predicts the gain itself and asks whether ranking
students by the predicted gain beats the classifier, on the same
school-disjoint folds as every other comparison in the project.

The gain comes from the raw file's t=1 row and is used as the TARGET only.
The regressor is ridge on the classifier's own preprocessor, so the two
differ in what they are fitted to and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from . import evaluate, labels, paths, schema, split
from .features import build_preprocessor
from .metrics import evaluate as score_metrics

# The cuts F1 derived from the data; evaluate() refuses a cut that does not
# reproduce the label exactly.
GAIN_THRESHOLDS = {schema.TARGET_WORD_ID: 27.0, schema.TARGET_WORD_ATTACK: 11.0}
GAIN_THRESHOLD = GAIN_THRESHOLDS[schema.TARGET_WORD_ID]
TARGET_MEASURE = "RMwidRS"
MIN_LEAKAGE_T = 0.5
RIDGE_ALPHA = 1.0
# The time-varying measures a late row could leak, as named in the raw file.
LATE_MEASURES = ("RMwidRS", "RMwdaRS", "NWFcls", "NWFwrc", "ORFwc", "SAwrS", "SAsrS", "SAtoS")


@dataclass(frozen=True)
class GainResult:
    """The classifier and the gain regressor on one shared fold plan."""

    classifier: evaluate.CVResult
    # Scored as P(gain >= cut) under the fold's Gaussian residuals: a monotone
    # function of the predicted gain, so ROC-AUC is the predicted gain's own,
    # and a 0.5 cut is exactly "predicted gain >= cut".
    regressor: evaluate.CVResult
    predicted_gain: np.ndarray  # (repeats, students)
    gain: np.ndarray  # (students,)
    comparison: evaluate.Comparison  # ROC-AUC; see ridge_minus_logistic()
    threshold: float

    def _per_repeat(self, metric: str) -> np.ndarray:
        errors = self.predicted_gain - self.gain
        if metric == "rmse":
            return np.sqrt((errors**2).mean(axis=1))
        if metric == "mae":
            return np.abs(errors).mean(axis=1)
        if metric == "r2":
            total = ((self.gain - self.gain.mean()) ** 2).sum()
            return 1.0 - (errors**2).sum(axis=1) / total
        raise ValueError(f"unknown regression metric {metric!r}")

    def ridge_minus_logistic(self) -> tuple[float, float, float]:
        """(delta, ci_low, ci_high) of regressor minus classifier ROC-AUC.

        paired_bootstrap names the better model first; this fixes the sign.
        """
        c = self.comparison
        if c.better == self.regressor.name:
            return c.delta, c.ci_low, c.ci_high
        return -c.delta, -c.ci_high, -c.ci_low

    def mean(self, metric: str) -> float:
        return float(self._per_repeat(metric).mean())

    def sd(self, metric: str) -> float:
        values = self._per_repeat(metric)
        return float(values.std(ddof=1)) if len(values) > 1 else 0.0


def build_gain_target(
    analysis: pd.DataFrame,
    longitudinal: pd.DataFrame,
    *,
    measure: str = TARGET_MEASURE,
    baseline_t: float = labels.BASELINE_T,
    outcome_t: float = labels.OUTCOME_T,
) -> pd.Series:
    """Build t0 -> t1 gain for students in ``analysis`` via pivot on ``t``."""
    wide = longitudinal.pivot_table(index="StuID", columns="t", values=measure, aggfunc="first")
    gain = wide[outcome_t] - wide[baseline_t]
    aligned = analysis["StuID"].map(gain)
    aligned.name = f"{measure}_gain"
    return aligned


def load_gain_target(
    analysis: pd.DataFrame,
    longitudinal_path: Path | None = None,
    *,
    measure: str = TARGET_MEASURE,
) -> pd.Series:
    """Load ``ECRIRawData.csv`` and build the raw gain target."""
    csv_path = longitudinal_path or paths.LONGITUDINAL_CSV
    longitudinal = pd.read_csv(csv_path)
    return build_gain_target(analysis, longitudinal, measure=measure)


def assert_no_late_timepoint_leakage(
    features: pd.DataFrame,
    student_ids: pd.Series,
    longitudinal: pd.DataFrame,
    *,
    min_t: float = MIN_LEAKAGE_T,
    measures: tuple[str, ...] = LATE_MEASURES,
    agreement: float = 0.95,
) -> None:
    """Refuse any feature that copies a t >= min_t value, by name or by value.

    A name check alone misses a late score under an innocent name, so every
    numeric feature is also compared with every measure's late values and with
    its late-minus-baseline gain. Agreeing on `agreement` of the students who
    have both is a copy.
    """
    for column in features.columns:
        if schema.is_leaking(column) or "_gain" in column.lower():
            raise ValueError(f"leaky late-timepoint column in features: {column}")
    ids = pd.Series(np.asarray(student_ids), index=features.index)
    numeric = features.select_dtypes("number")
    wide = {
        measure: longitudinal.pivot_table(
            index="StuID", columns="t", values=measure, aggfunc="first"
        )
        for measure in measures
        if measure in longitudinal.columns
    }
    for measure, table in wide.items():
        for t in [t for t in table.columns if t >= min_t]:
            late = {f"{measure} at t={t:g}": table[t]}
            if labels.BASELINE_T in table.columns:
                late[f"{measure} gain to t={t:g}"] = table[t] - table[labels.BASELINE_T]
            for what, values in late.items():
                aligned = ids.map(values)
                for column in numeric.columns:
                    both = numeric[column].notna() & aligned.notna()
                    if both.sum() < 10:
                        continue
                    same = np.isclose(numeric.loc[both, column], aligned[both]).mean()
                    if same >= agreement:
                        raise ValueError(f"feature {column} copies {what} ({same:.0%} equal)")


def _regressor(X_train: pd.DataFrame) -> Pipeline:
    return Pipeline([("pre", build_preprocessor(X_train)), ("reg", Ridge(alpha=RIDGE_ALPHA))])


def _cross_validate_regressor(
    X: pd.DataFrame, y: pd.Series, gain: np.ndarray, plan: evaluate.FoldPlan, threshold: float
) -> tuple[evaluate.CVResult, np.ndarray]:
    y_true = y.to_numpy(int)
    scores = np.full((plan.n_repeats, len(X)), np.nan)
    predicted = np.full((plan.n_repeats, len(X)), np.nan)
    per_fold = []
    for r, folds in enumerate(plan.repeats):
        for train_idx, test_idx in folds:
            model = _regressor(X.iloc[train_idx])
            model.fit(X.iloc[train_idx], gain[train_idx])
            residual = gain[train_idx] - model.predict(X.iloc[train_idx])
            spread = float(np.std(residual, ddof=1))
            pred = model.predict(X.iloc[test_idx])
            predicted[r, test_idx] = pred
            scores[r, test_idx] = ndtr((pred - threshold) / spread)
            per_fold.append(score_metrics(y_true[test_idx], scores[r, test_idx]))
    result = evaluate.CVResult(
        name="ridge_gain",
        description=f"ridge on the raw gain, scored P(gain >= {threshold:g})",
        oof_scores=scores,
        y_true=y_true,
        per_repeat=[score_metrics(y_true, scores[r]) for r in range(plan.n_repeats)],
        per_fold=per_fold,
    )
    return result, predicted


def evaluate_gain_regression(
    frame: pd.DataFrame,
    gain: pd.Series,
    target: str = schema.TARGET_WORD_ID,
    *,
    strategy: str = "school",
    n_folds: int = 5,
    repeats: int = 10,
    seed: int = 20260101,
    n_boot: int = 4000,
    threshold: float | None = None,
) -> GainResult:
    """Ridge on the gain against the registered logistic, on one fold plan.

    The plan is built exactly as `evaluate.run_models` builds it, so the
    classifier here is the model-comparison logistic, number for number.
    """
    threshold = GAIN_THRESHOLDS[target] if threshold is None else threshold
    X, y, groups = split.features_and_target(frame, target)
    gain = gain.reindex(X.index)
    if gain.isna().any():
        raise ValueError(f"no raw gain for {int(gain.isna().sum())} labelled students")
    if not np.array_equal((gain.to_numpy() >= threshold).astype(int), y.to_numpy()):
        raise ValueError(f"gain >= {threshold:g} does not reproduce {target}; check the cut")
    plan = evaluate.make_fold_plan(
        X, y, groups, strategy=strategy, n_folds=n_folds, repeats=repeats, seed=seed
    )
    classifier = evaluate.cross_validate(X, y, plan, "logistic", seed=seed)
    regressor, predicted = _cross_validate_regressor(X, y, gain.to_numpy(float), plan, threshold)
    return GainResult(
        classifier=classifier,
        regressor=regressor,
        predicted_gain=predicted,
        gain=gain.to_numpy(float),
        comparison=evaluate.paired_bootstrap(regressor, classifier, n_boot=n_boot, seed=seed),
        threshold=threshold,
    )
