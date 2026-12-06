"""SHAP explanations for the logistic model (T33).

SHAP is optional.  The dependency is imported only when this module is used,
so the core package and CI's default install remain lightweight.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import paths, split  # noqa: E402
from .models import zoo  # noqa: E402


@dataclass(frozen=True)
class ShapResult:
    summary: pd.DataFrame
    students: pd.DataFrame
    figure: str
    expected_logit: float


def _raw_feature_for_transformed(name: str, raw: list[str]) -> str:
    """Map one transformed column back to its teacher-readable raw column."""
    if name.startswith("missingindicator_"):
        return name.removeprefix("missingindicator_")
    candidates = [c for c in raw if name == c or name.startswith(f"{c}_")]
    return max(candidates, key=len) if candidates else name


def _rank(values: pd.Series) -> pd.Series:
    return values.rank(method="average").to_numpy()


def spearman_with_permutation(shap_table: pd.DataFrame, permutation: pd.DataFrame) -> float:
    """Spearman rho between SHAP mean magnitude and permutation AUC drops."""
    shared = shap_table.index.intersection(permutation.index)
    if len(shared) < 3:
        return float("nan")
    a = _rank(shap_table.loc[shared, "mean_abs_shap"])
    b = _rank(permutation.loc[shared, "auc_drop_mean"])
    return float(np.corrcoef(a, b)[0, 1])


def compare_with_permutation(
    shap_table: pd.DataFrame, permutation: pd.DataFrame, *, shifts: int = 5
) -> dict[str, object]:
    """Spearman rho, the largest rank shifts, and which permutation drops are noise.

    A permutation drop whose SD is at least its mean is within noise of zero
    (interpret.meaningful), so a rank shift onto it is not evidence either way.
    """
    shared = [f for f in shap_table.index if f in permutation.index]
    shap_rank = {f: i + 1 for i, f in enumerate(shap_table.index)}
    perm_rank = {f: i + 1 for i, f in enumerate(permutation.index)}
    noisy = {
        f
        for f in shared
        if permutation.loc[f, "auc_drop_sd"] >= permutation.loc[f, "auc_drop_mean"]
    }
    ordered = sorted(shared, key=lambda f: (-abs(shap_rank[f] - perm_rank[f]), shap_rank[f]))
    return {
        "spearman_rho": spearman_with_permutation(shap_table, permutation),
        "shifts": [
            {
                "feature": f,
                "shap_rank": shap_rank[f],
                "permutation_rank": perm_rank[f],
                "permutation_noisy": f in noisy,
            }
            for f in ordered[:shifts]
        ],
        "noisy": sorted(noisy, key=lambda f: perm_rank[f]),
    }


def describe_shift(shift: dict[str, object]) -> str:
    """One report line for a rank shift, with its direction spelled out."""
    shap_rank, perm_rank = shift["shap_rank"], shift["permutation_rank"]
    direction = "higher under SHAP" if shap_rank < perm_rank else "higher under permutation"
    noise = "; its permutation drop is within noise of zero" if shift["permutation_noisy"] else ""
    return (
        f"`{shift['feature']}`: SHAP rank {shap_rank}, permutation rank {perm_rank} "
        f"({direction}{noise})"
    )


def run(
    frame: pd.DataFrame,
    target: str,
    *,
    seed: int = 20260101,
    top: int = 14,
    plot: bool = True,
    students: bool = True,
) -> ShapResult:
    """Fit logistic and return raw-feature global and per-student SHAP values."""
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError("T33 explanations need the optional `explain` extra") from exc

    X, y, _ = split.features_and_target(frame, target)
    spec = zoo.BY_NAME["logistic"]
    pipeline = zoo.build_from_spec(spec, X, seed=seed)
    pipeline.fit(X, y)
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    transformed = pre.transform(X)
    transformed_names = [str(n) for n in pre.get_feature_names_out()]
    explanation = shap.LinearExplainer(clf, transformed)(transformed)
    values = np.asarray(explanation.values, dtype=float)
    if values.ndim == 3:  # compatibility with older SHAP binary output
        values = values[:, :, 1]

    raw = list(X.columns)
    mapping = [_raw_feature_for_transformed(name, raw) for name in transformed_names]
    raw_values = np.zeros((len(X), len(raw)), dtype=float)
    raw_index = {name: i for i, name in enumerate(raw)}
    for j, name in enumerate(mapping):
        if name in raw_index:
            raw_values[:, raw_index[name]] += values[:, j]

    summary = pd.DataFrame(
        {
            "mean_abs_shap": np.abs(raw_values).mean(axis=0),
            "mean_shap": raw_values.mean(axis=0),
        },
        index=raw,
    ).sort_values("mean_abs_shap", ascending=False)
    summary.index.name = "feature"

    expected = float(np.asarray(explanation.base_values).reshape(-1)[0])
    if not students:
        return ShapResult(summary, pd.DataFrame(), "", expected)

    probabilities = pipeline.predict_proba(X)[:, 1]
    student_ids = frame["StuID"].to_numpy() if "StuID" in frame else np.arange(len(frame))
    rows: list[dict[str, object]] = []
    for i, student_id in enumerate(student_ids):
        order = np.argsort(-np.abs(raw_values[i]))
        for rank, j in enumerate(order, start=1):
            rows.append(
                {
                    "StuID": student_id,
                    "rank": rank,
                    "feature": raw[j],
                    "feature_value": X.iloc[i, j],
                    "shap_logit": raw_values[i, j],
                    "abs_shap_logit": abs(raw_values[i, j]),
                    "p_adequate_growth": probabilities[i],
                }
            )
    per_student = pd.DataFrame(rows)
    if not plot:
        return ShapResult(summary, per_student, "", expected)

    paths.ensure_dirs()
    fig, _ = plt.subplots(figsize=(9, max(3.5, 0.34 * min(top, len(summary)) + 1.2)))
    shap.summary_plot(
        raw_values,
        X[raw],
        feature_names=raw,
        max_display=top,
        show=False,
        plot_type="dot",
    )
    fig = plt.gcf()
    fig.tight_layout()
    output = paths.FIGURES / "shap_summary_logistic.png"
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return ShapResult(summary, per_student, paths.rel(output), expected)
