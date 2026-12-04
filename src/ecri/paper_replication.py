"""Paper-protocol replication helpers for T35.

The project normally evaluates a broader, leakage-guarded feature contract.  The
NeurIPS paper instead describes 16 inputs and represents missing measurements
as -1.  Keeping that protocol in this module makes the comparison explicit
rather than letting a result labelled "replication" quietly use a different
feature set or metric.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import evaluate, schema, split
from .features import PreprocessorConfig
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

# Table 1, all-student logistic-regression entries.  The paper calls its
# precision-recall area "AUC"; the project calls the same quantity AP so it is
# never confused with ROC-AUC.
PUBLISHED_LOGISTIC = {
    schema.TARGET_WORD_ID: {
        "label": "Word Identification",
        "school": {"accuracy": 0.6119, "average_precision": 0.6121},
        "student": {"accuracy": 0.6207, "average_precision": 0.6201},
    },
    schema.TARGET_WORD_ATTACK: {
        "label": "Word Attack",
        "school": {"accuracy": 0.5923, "average_precision": 0.5591},
        "student": {"accuracy": 0.6281, "average_precision": 0.5666},
    },
}

PAPER_PREPROCESSOR = PreprocessorConfig(
    numeric_impute="constant",
    fill_value=-1,
    add_indicator=False,
    scale=True,
    categorical="ordinal",
)


@dataclass(frozen=True)
class ProtocolRun:
    """Paired baseline/free-lunch results for one target and split policy."""

    target: str
    strategy: str
    results: dict[str, evaluate.CVResult]
    ap_comparison: evaluate.Comparison
    accuracy_comparison: evaluate.Comparison


def paper_logistic_spec(*, include_freelunch: bool = False) -> zoo.ModelSpec:
    """The paper-like logistic model, optionally with the school FRL feature."""
    columns = PAPER_FEATURES + (("FreeLunch",) if include_freelunch else ())
    return zoo.ModelSpec(
        name="paper_logistic_freelunch" if include_freelunch else "paper_logistic",
        description=(
            "paper 16 inputs, -1 missing sentinel, plus school free-lunch rate"
            if include_freelunch
            else "paper 16 inputs with -1 missing sentinel"
        ),
        family="linear",
        estimator=zoo.BY_NAME["logistic"].estimator,
        preprocessor=PAPER_PREPROCESSOR,
        columns=columns,
    )


def run(
    frame: pd.DataFrame,
    target: str,
    *,
    strategy: str,
    n_folds: int = 5,
    repeats: int = 10,
    seed: int = 20260101,
    n_boot: int = 2000,
) -> ProtocolRun:
    """Run the paper-like baseline and its FRL re-test on common folds."""
    missing = [column for column in (*PAPER_FEATURES, "FreeLunch") if column not in frame]
    if missing:
        raise ValueError(f"paper-protocol frame is missing {missing}")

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
    base = paper_logistic_spec()
    with_freelunch = paper_logistic_spec(include_freelunch=True)
    results = {
        "paper_protocol": evaluate.cross_validate(
            X, y, plan, base, seed=seed, label="paper_protocol"
        ),
        "paper_protocol_plus_freelunch": evaluate.cross_validate(
            X, y, plan, with_freelunch, seed=seed, label="paper_protocol_plus_freelunch"
        ),
    }
    return ProtocolRun(
        target=target,
        strategy=strategy,
        results=results,
        ap_comparison=evaluate.paired_bootstrap(
            results["paper_protocol_plus_freelunch"],
            results["paper_protocol"],
            metric="average_precision",
            n_boot=n_boot,
            seed=seed,
        ),
        accuracy_comparison=evaluate.paired_bootstrap(
            results["paper_protocol_plus_freelunch"],
            results["paper_protocol"],
            metric="accuracy",
            n_boot=n_boot,
            seed=seed,
        ),
    )


def side_by_side(run: ProtocolRun) -> dict[str, float | str]:
    """One paper-versus-replication row for the report table."""
    paper = PUBLISHED_LOGISTIC[run.target][run.strategy]
    result = run.results["paper_protocol"]
    return {
        "task": PUBLISHED_LOGISTIC[run.target]["label"],
        "split": f"{run.strategy}-split",
        "paper_accuracy": paper["accuracy"],
        "replication_accuracy": result.mean("accuracy"),
        "replication_accuracy_sd": result.sd("accuracy"),
        "accuracy_gap": result.mean("accuracy") - paper["accuracy"],
        "paper_pr_auc": paper["average_precision"],
        "replication_pr_auc": result.mean("average_precision"),
        "replication_pr_auc_sd": result.sd("average_precision"),
        "pr_auc_gap": result.mean("average_precision") - paper["average_precision"],
    }


def freelunch_row(run: ProtocolRun) -> dict[str, float | str]:
    """One paired free-lunch re-test row for the report table."""
    base = run.results["paper_protocol"]
    enriched = run.results["paper_protocol_plus_freelunch"]
    return {
        "task": PUBLISHED_LOGISTIC[run.target]["label"],
        "split": f"{run.strategy}-split",
        "baseline_accuracy": base.mean("accuracy"),
        "freelunch_accuracy": enriched.mean("accuracy"),
        "baseline_pr_auc": base.mean("average_precision"),
        "freelunch_pr_auc": enriched.mean("average_precision"),
        "pr_auc_delta": run.ap_comparison.delta,
        "pr_auc_ci_low": run.ap_comparison.ci_low,
        "pr_auc_ci_high": run.ap_comparison.ci_high,
        "pr_auc_verdict": "clears noise" if run.ap_comparison.decisive else "within noise",
    }
