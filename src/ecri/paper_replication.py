"""Paper-protocol replication (T35).

The project normally evaluates a broader, leakage-guarded feature contract.
The NeurIPS paper instead describes 16 inputs and represents a missing
measurement as -1. Keeping that protocol in this module makes the comparison
explicit rather than letting a result labelled "replication" quietly use a
different feature set or metric.

Every model in the paper's Table 1 baseline set is run: logistic regression,
XGBoost, LightGBM, MLP (Zeros) and MaskMLP, on both of its split settings.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import evaluate, schema, split
from .features import NATIVE_NAN, PreprocessorConfig
from .masked_mlp import MaskedMLPClassifier
from .models import zoo

# Section 4.1 of the paper: eight beginning-of-year assessments, Gender, Tx,
# Age, and five classroom / teacher variables.  Do not add project-only
# variables here: the point of this module is protocol fidelity.
PAPER_FEATURES = (
    "Gender",
    "Tx",
    "Age1b",
    "NWFcls",
    "NWFwrc",
    "ORFwc",
    "SAwrS",
    "SAsrS",
    "SAtoS",
    "RMwidRS",
    "RMwdaRS",
    "Tier2_N",
    "grp_rate",
    "rcmistot",
    "gnrl_fid",
    "TKPctCrct",
)

TASKS = {schema.TARGET_WORD_ID: "Word Identification", schema.TARGET_WORD_ATTACK: "Word Attack"}
WI, WA = schema.TARGET_WORD_ID, schema.TARGET_WORD_ATTACK

# Table 1, "All Students" rows, as (accuracy, PR-area). The paper calls its
# precision-recall area "AUC"; the project calls it AP (average precision) so
# it is never confused with ROC-AUC.
PUBLISHED: dict[str, dict] = {
    "logistic": {
        "label": "Logistic regression",
        WI: {"school": (0.6119, 0.6121), "student": (0.6207, 0.6201)},
        WA: {"school": (0.5923, 0.5591), "student": (0.6281, 0.5666)},
    },
    "xgboost": {
        "label": "XGBoost",
        WI: {"school": (0.6503, 0.6515), "student": (0.6607, 0.6603)},
        WA: {"school": (0.6090, 0.5817), "student": (0.6119, 0.5743)},
    },
    "lightgbm": {
        "label": "LightGBM",
        WI: {"school": (0.6651, 0.6653), "student": (0.6711, 0.6702)},
        WA: {"school": (0.6223, 0.5593), "student": (0.6385, 0.5763)},
    },
    "mlp_zeros": {
        "label": "MLP (Zeros)",
        WI: {"school": (0.6725, 0.6670), "student": (0.6756, 0.6745)},
        WA: {"school": (0.6535, 0.6303), "student": (0.6756, 0.6368)},
    },
    "maskmlp": {
        "label": "MaskMLP",
        WI: {"school": (0.6726, 0.6693), "student": (0.6919, 0.6899)},
        WA: {"school": (0.6697, 0.6545), "student": (0.6741, 0.6485)},
    },
}
PAPER_MODELS: tuple[str, ...] = tuple(PUBLISHED)
STRATEGIES = ("school", "student")

PAPER_PREPROCESSOR = PreprocessorConfig(
    numeric_impute="constant",
    fill_value=-1,
    add_indicator=False,
    scale=True,
    categorical="ordinal",
)


def paper_spec(model: str, *, include_freelunch: bool = False) -> zoo.ModelSpec:
    """One Table-1 model on the paper's 16 inputs, optionally plus free lunch.

    Logistic regression gets the -1 sentinel before scaling. The boosters take
    NaN natively. Both MLPs use the MaskMLP network, which min-max scales and
    encodes missing as -1 itself; MLP (Zeros) fills 0 instead and skips
    pre-training, which is the paper's own contrast.
    """
    if model not in PUBLISHED:
        raise ValueError(f"unknown paper model {model!r}; known: {list(PUBLISHED)}")
    columns = PAPER_FEATURES + (("FreeLunch",) if include_freelunch else ())
    requires = None
    preprocessor = NATIVE_NAN
    family = "neural"
    if model == "logistic":
        estimator, preprocessor, family = (
            zoo.BY_NAME["logistic"].estimator,
            PAPER_PREPROCESSOR,
            "linear",
        )
    elif model in {"xgboost", "lightgbm"}:
        estimator, requires, family = (
            zoo.BY_NAME[model].estimator,
            zoo.BY_NAME[model].requires,
            "tree",
        )
    elif model == "mlp_zeros":

        def estimator(seed: int) -> MaskedMLPClassifier:
            return MaskedMLPClassifier(pretrain_epochs=0, missing_value=0.0, random_state=seed)

    else:

        def estimator(seed: int) -> MaskedMLPClassifier:
            return MaskedMLPClassifier(random_state=seed)

    suffix = "_freelunch" if include_freelunch else ""
    return zoo.ModelSpec(
        name=f"paper_{model}{suffix}",
        description=f"paper protocol {PUBLISHED[model]['label']}"
        + (" plus school free-lunch rate" if include_freelunch else ""),
        family=family,
        estimator=estimator,
        preprocessor=preprocessor,
        columns=columns,
        requires=requires,
        native_nan=preprocessor is NATIVE_NAN,
    )


@dataclass(frozen=True)
class ProtocolRun:
    """Every paper model, and the free-lunch logistic re-test, on common folds."""

    target: str
    strategy: str
    # Keyed by paper model, plus "logistic_freelunch".
    results: dict[str, evaluate.CVResult]
    ap_comparison: evaluate.Comparison
    accuracy_comparison: evaluate.Comparison

    def freelunch_effect(self, metric: str = "average_precision") -> tuple[float, float, float]:
        """(delta, ci_low, ci_high) of free lunch added minus the 16 inputs alone."""
        c = self.ap_comparison if metric == "average_precision" else self.accuracy_comparison
        if c.better == self.results["logistic_freelunch"].name:
            return c.delta, c.ci_low, c.ci_high
        return -c.delta, -c.ci_high, -c.ci_low


def run(
    frame: pd.DataFrame,
    target: str,
    *,
    strategy: str,
    models: tuple[str, ...] = PAPER_MODELS,
    n_folds: int = 5,
    repeats: int = 10,
    seed: int = 20260101,
    n_boot: int = 2000,
) -> ProtocolRun:
    """Run the paper models and the free-lunch re-test on one fold plan."""
    missing = [column for column in (*PAPER_FEATURES, "FreeLunch") if column not in frame]
    if missing:
        raise ValueError(f"paper-protocol frame is missing {missing}")
    if "logistic" not in models:
        raise ValueError("the free-lunch re-test needs the paper's logistic regression")

    # Build the plan from the baseline columns only.  Feature variants must
    # share it exactly or the free-lunch comparison would not be paired.
    X, y, groups = split.features_and_target(frame, target)
    plan = evaluate.make_fold_plan(
        X.loc[:, list(PAPER_FEATURES)],
        y,
        groups,
        strategy=strategy,
        n_folds=n_folds,
        repeats=repeats,
        seed=seed,
    )
    results = {
        model: evaluate.cross_validate(X, y, plan, paper_spec(model), seed=seed) for model in models
    }
    results["logistic_freelunch"] = evaluate.cross_validate(
        X, y, plan, paper_spec("logistic", include_freelunch=True), seed=seed
    )
    enriched, base = results["logistic_freelunch"], results["logistic"]
    return ProtocolRun(
        target=target,
        strategy=strategy,
        results=results,
        ap_comparison=evaluate.paired_bootstrap(
            enriched, base, metric="average_precision", n_boot=n_boot, seed=seed
        ),
        accuracy_comparison=evaluate.paired_bootstrap(
            enriched, base, metric="accuracy", n_boot=n_boot, seed=seed
        ),
    )


def side_by_side(run: ProtocolRun) -> list[dict[str, float | str]]:
    """Paper-versus-replication rows for the report table, one per model."""
    rows = []
    for model, result in run.results.items():
        if model not in PUBLISHED:
            continue
        accuracy, pr_area = PUBLISHED[model][run.target][run.strategy]
        rows.append(
            {
                "task": TASKS[run.target],
                "split": f"{run.strategy}-split",
                "model": PUBLISHED[model]["label"],
                "paper_accuracy": accuracy,
                "replication_accuracy": result.mean("accuracy"),
                "replication_accuracy_sd": result.sd("accuracy"),
                "accuracy_gap": result.mean("accuracy") - accuracy,
                "paper_pr_auc": pr_area,
                "replication_pr_auc": result.mean("average_precision"),
                "replication_pr_auc_sd": result.sd("average_precision"),
                "pr_auc_gap": result.mean("average_precision") - pr_area,
            }
        )
    return rows


def freelunch_row(run: ProtocolRun) -> dict[str, float | str]:
    """One paired free-lunch re-test row for the report table."""
    base = run.results["logistic"]
    enriched = run.results["logistic_freelunch"]
    delta, low, high = run.freelunch_effect()
    return {
        "task": TASKS[run.target],
        "split": f"{run.strategy}-split",
        "baseline_accuracy": base.mean("accuracy"),
        "freelunch_accuracy": enriched.mean("accuracy"),
        "baseline_pr_auc": base.mean("average_precision"),
        "freelunch_pr_auc": enriched.mean("average_precision"),
        "pr_auc_delta": delta,
        "pr_auc_ci_low": low,
        "pr_auc_ci_high": high,
        "pr_auc_verdict": "clears noise" if low > 0 or high < 0 else "within noise",
    }
