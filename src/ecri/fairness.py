"""Bootstrap fairness slices for the out-of-fold risk ranker (T34)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import evaluate as cv
from .metrics import evaluate

SLICE_COLUMNS = ("LEP", "SpEd", "Gender", "Tx", "FreeLunchTercile")


def add_free_lunch_tercile(frame: pd.DataFrame) -> pd.DataFrame:
    """Add school free-lunch terciles without using the outcome or score."""
    if "FreeLunch" not in frame:
        raise ValueError("FreeLunch is required for the school free-lunch slice")
    out = frame.copy()
    ranks = out["FreeLunch"].rank(method="first")
    out["FreeLunchTercile"] = pd.qcut(ranks, 3, labels=["low", "middle", "high"], duplicates="drop")
    return out


def _metric(y: np.ndarray, score: np.ndarray, name: str) -> float:
    return float(getattr(evaluate(y, score), name))


def _intervals(
    y: np.ndarray,
    score: np.ndarray,
    other_y: np.ndarray,
    other_score: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    values = {name: [] for name in ("auc", "recall", "auc_gap", "recall_gap")}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        other_idx = rng.integers(0, len(other_y), len(other_y))
        y_b, score_b = y[idx], score[idx]
        other_y_b, other_score_b = other_y[other_idx], other_score[other_idx]
        subgroup = evaluate(y_b, score_b)
        complement = evaluate(other_y_b, other_score_b)
        values["recall"].append(subgroup.recall_at_risk)
        values["recall_gap"].append(subgroup.recall_at_risk - complement.recall_at_risk)
        if not np.isnan(subgroup.roc_auc) and not np.isnan(complement.roc_auc):
            values["auc"].append(subgroup.roc_auc)
            values["auc_gap"].append(subgroup.roc_auc - complement.roc_auc)
    result: dict[str, float] = {}
    for name, samples in values.items():
        result[f"{name}_low"], result[f"{name}_high"] = (
            (float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)))
            if samples
            else (float("nan"), float("nan"))
        )
    return result


def analyze(
    oof: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = 20260101,
) -> pd.DataFrame:
    """Return one row per subgroup with metrics, intervals, and gap intervals."""
    data = add_free_lunch_tercile(oof)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for column in SLICE_COLUMNS:
        if column not in data:
            raise ValueError(f"missing fairness slice column {column!r}")
        for value in data[column].dropna().unique():
            subgroup = data[data[column] == value]
            complement = data[data[column] != value]
            y = subgroup["y_true"].to_numpy(int)
            score = subgroup["score"].to_numpy(float)
            other_y = complement["y_true"].to_numpy(int)
            other_score = complement["score"].to_numpy(float)
            metrics = evaluate(y, score)
            intervals = _intervals(y, score, other_y, other_score, n_boot=n_boot, rng=rng)
            row = {
                "slice": column,
                "group": str(value),
                "n": len(subgroup),
                "positive_rate": float(y.mean()),
                "auc": metrics.roc_auc,
                "recall_at_risk": metrics.recall_at_risk,
                "auc_gap_vs_rest": metrics.roc_auc - _metric(other_y, other_score, "roc_auc"),
                "recall_gap_vs_rest": metrics.recall_at_risk
                - _metric(other_y, other_score, "recall_at_risk"),
            }
            row.update(
                {
                    "auc_low": intervals["auc_low"],
                    "auc_high": intervals["auc_high"],
                    "recall_low": intervals["recall_low"],
                    "recall_high": intervals["recall_high"],
                    "auc_gap_low": intervals["auc_gap_low"],
                    "auc_gap_high": intervals["auc_gap_high"],
                    "recall_gap_low": intervals["recall_gap_low"],
                    "recall_gap_high": intervals["recall_gap_high"],
                }
            )
            row["auc_gap_verdict"] = (
                "gap clears noise"
                if row["auc_gap_low"] > 0 or row["auc_gap_high"] < 0
                else "within noise"
            )
            row["recall_gap_verdict"] = (
                "gap clears noise"
                if row["recall_gap_low"] > 0 or row["recall_gap_high"] < 0
                else "within noise"
            )
            rows.append(row)
    return pd.DataFrame(rows)


def slice_table(
    result: cv.CVResult,
    frame: pd.DataFrame,
    target: str,
    *,
    n_boot: int = 2000,
    seed: int = 20260101,
    meta: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Slice an already cross-validated model; `frame` is the frame it was fit on.

    School context is joined here for the free-lunch slice labels only. The
    audited model must be the shipped one, whose inputs never include FreeLunch
    (F13): fitting on the joined frame audited a 23-input model instead.
    """
    from .loader import join_school_meta

    joined, _ = join_school_meta(frame, meta=meta)
    if "FreeLunch" not in joined:
        raise FileNotFoundError("MetaData.csv is required for the free-lunch fairness slice")
    return analyze(cv.oof_frame(result, joined, target), n_boot=n_boot, seed=seed)
