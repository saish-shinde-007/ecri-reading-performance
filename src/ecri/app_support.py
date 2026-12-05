"""Testable presentation helpers for the Streamlit support-queue app.

The app calls :func:`ecri.inference.rank` for every score.  This module only
adds explanations for a fitted logistic model; it never changes a score or
turns a rank into a flag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .persist import ModelBundle

MODEL_CARD_URL = (
    "https://github.com/saish-shinde-007/ecri-reading-performance/blob/main/docs/model_card.md"
)


def scope_message(bundle: ModelBundle) -> str:
    """Plain-language scope warning shown before a file is uploaded."""
    population = bundle.metadata.get("population", {})
    tiers = population.get("training_tiers") or []
    tier_text = ", ".join(f"Tier {float(tier):g}" for tier in tiers) or "the recorded tiers"
    key = population.get("key_feature") or "the baseline Woodcock score"
    return (
        f"Scope: this ranking was fit for {tier_text} readers with a baseline {key}. "
        "It is not a whole-school screener; keep the notes and missing-fields columns visible."
    )


def threshold_message(bundle: ModelBundle) -> str:
    """Explain the cost assumption without instructing the UI to show a flag."""
    operating = bundle.metadata["operating_points"]
    ratio = float(operating["recommended_cost_ratio"])
    flagged = 100 * float(operating["recommended"]["flagged_rate"])
    return (
        f"No automatic flag is shown. The recorded {ratio:g}:1 miss-to-false-flag "
        f"assumption would flag {flagged:.1f}% of the evaluation population; use the "
        "support budget to decide who receives review first."
    )


def performance_uncertainty_message(bundle: ModelBundle) -> str:
    """Describe the saved model's evaluation variation without overclaiming a CI."""
    evaluation = bundle.metadata["evaluation"]
    cv = bundle.metadata["cv"]
    return (
        f"Evaluation uncertainty: AUC was {float(cv['auc_mean']):.3f} ± "
        f"{float(cv['auc_sd']):.3f} across {int(evaluation['repeats'])} repeated "
        f"{evaluation['strategy']}-split runs. This describes performance variation, "
        "not a confidence interval for an individual reader's probability."
    )


def feature_frame(records: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame:
    """Extract validated numeric model inputs after ``rank`` has accepted a CSV."""
    frame = records.reset_index(drop=True)
    values = pd.DataFrame(index=frame.index)
    for column in bundle.features:
        values[column] = (
            pd.to_numeric(frame[column], errors="coerce") if column in frame else np.nan
        )
    return values


def ranked_input_order(bundle: ModelBundle, values: pd.DataFrame) -> np.ndarray:
    """The stable source-row ordering used by ``inference.rank``."""
    probability = bundle.predict_proba(values)
    return np.argsort(-(1.0 - probability), kind="stable")


def local_drivers(
    bundle: ModelBundle, values: pd.DataFrame, row: int, *, top: int = 5
) -> pd.DataFrame:
    """Return the largest logistic contributions for one accepted input row.

    Contributions are in the fitted model's pre-calibration log-odds space,
    not causal effects and not probability points.  Positive values move the
    model toward adequate growth; negative values move it toward greater risk.
    """
    pipeline = bundle.pipeline
    classifier = pipeline.named_steps["clf"]
    if not hasattr(classifier, "coef_"):
        return pd.DataFrame(columns=["feature", "direction", "logit_contribution"])
    preprocessor = pipeline.named_steps["pre"]
    transformed = np.asarray(preprocessor.transform(values.iloc[[row]]), dtype=float).ravel()
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    contributions = transformed * np.asarray(classifier.coef_[0], dtype=float)
    grouped = {feature: 0.0 for feature in bundle.features}
    for name, contribution in zip(names, contributions, strict=True):
        feature = next(
            (
                candidate
                for candidate in sorted(bundle.features, key=len, reverse=True)
                if name == candidate or name.startswith(f"{candidate}_")
            ),
            name,
        )
        grouped[feature] = grouped.get(feature, 0.0) + float(contribution)
    table = pd.DataFrame({"feature": list(grouped), "logit_contribution": list(grouped.values())})
    table = table.loc[table["logit_contribution"].abs().sort_values(ascending=False).index]
    table = table.head(top).reset_index(drop=True)
    table["direction"] = np.where(
        table["logit_contribution"] >= 0,
        "toward adequate growth",
        "toward greater risk",
    )
    return table.loc[:, ["feature", "direction", "logit_contribution"]]
