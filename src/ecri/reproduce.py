"""The reproduction gate (T39).

`ecri reproduce` re-derives the project's headline numbers from the pinned data
and compares them with results/expected.json, the committed record. Every
number must agree to within half a unit in the third decimal.

A mismatch means the code, the data or the environment changed what the
project reports. Find out which before re-recording with `--write`: a change
that moves a published number is a finding, not a formatting update.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from . import (
    clean,
    evaluate,
    fairness,
    gain_regression,
    interpret,
    labels,
    loader,
    maskmlp_study,
    paper_replication,
    paths,
    persist,
    schema,
    sources,
    split,
)
from .models import zoo

EXPECTED_PATH = paths.ROOT / "results" / "expected.json"
README_PATH = paths.ROOT / "README.md"
FORMAT = 2
# "Agrees to 3 dp": within half a unit in the third decimal.
TOLERANCE = 5e-4

# Counts of students crossing a fixed cut, rather than continuous scores. They
# are bit-exact on the recording platform, but on another one a tree ensemble
# can resolve a near-tied split differently, move a score by a tree's worth
# (1/500), and flip a student sitting near the cut: on x86-64 the forest's
# at-risk recall moved by three such flips (6.7e-4) while every continuous
# number held. They are gated on the recording platform (OS and CPU) and
# reported elsewhere; every conclusion rests on the continuous numbers.
THRESHOLDED = frozenset(
    {
        "recall_at_risk",
        "recall_gap_vs_rest",
        "recall_gap_low",
        "recall_gap_high",
        "accuracy_mean",
        "accuracy_sd",
        "accuracy_at_cut",
    }
)

# Models whose fits differ across platforms. XGBoost's row and column
# subsampling does not give the same model on every platform: on Linux x86-64
# its AUC moved by 6e-4 and its paper-protocol average precision by up to
# 2.1e-3, while LightGBM (which samples with its own generator) and every
# other model held. Its numbers are gated on the recording platform only.
PLATFORM_DEPENDENT_MODELS = frozenset({"xgboost"})

CANONICAL: dict[str, Any] = {
    "target": "RMwidRS_target",
    "strategy": "school",
    "n_folds": 5,
    "repeats": 10,
    "bootstrap": 4000,
    "seed": 20260101,
    "reference": "logistic",
    "bundle_model": "logistic",
    "bundle_repeats": 5,
    # T33: permutation repeats behind the SHAP agreement, as `ecri explain`.
    "explain_repeats": 3,
}

# F8's nine models, then phase 2b's boosters (T29) and MaskMLP variants (T32).
# A model joins the gate by being added here and the record re-written.
CANONICAL_MODELS: tuple[str, ...] = (
    "logistic",
    "random_forest",
    "hist_gradient_boosting",
    "hgb_native_nan",
    "mlp",
    "tree_depth3",
    "logistic_baseline_only",
    "stratified",
    "majority",
    "xgboost",
    "lightgbm",
    "masked_mlp",
    "masked_mlp_blocks",
    "masked_mlp_nopretrain",
)

DISPLAY = {
    "logistic": "Logistic regression",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Hist gradient boosting",
    "hgb_native_nan": "Hist GB, native NaN",
    "mlp": "MLP (32-16)",
    "tree_depth3": "Decision tree, depth 3",
    "logistic_baseline_only": "Logistic, baseline score only",
    "stratified": "Stratified guess",
    "majority": "Majority class",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "masked_mlp": "MaskMLP, masked cells",
    "masked_mlp_blocks": "MaskMLP, masked blocks",
    "masked_mlp_nopretrain": "MaskMLP network, no pre-training",
}

# The sections compared number by number. Environment and data are reported,
# not compared: they explain a mismatch rather than constitute one.
COMPARED = (
    "label_rule",
    "model_comparison",
    "deployed_model",
    "raw_features",
    "maskmlp",
    "gain_regression",
    "fairness",
    "paper_replication",
    "explanations",
)

# Optional packages the canonical record cannot be made without.
REQUIRED_EXTRAS = {"xgboost": "boost", "lightgbm": "boost", "shap": "explain"}

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"


class ReproductionError(RuntimeError):
    """The gate could not run: wrong data, or a changed canonical config."""


def _r(x: float) -> float:
    return round(float(x), 6)


def _paired(c: evaluate.Comparison, first: str) -> dict[str, Any]:
    """A paired comparison as `first` minus the other, whichever won."""
    if c.better == first:
        delta, low, high = c.delta, c.ci_low, c.ci_high
    else:
        delta, low, high = -c.delta, -c.ci_high, -c.ci_low
    return {"delta": _r(delta), "ci_low": _r(low), "ci_high": _r(high), "decisive": c.decisive}


def _metrics(result: evaluate.CVResult) -> dict[str, float]:
    return {
        "auc_mean": _r(result.mean()),
        "auc_sd": _r(result.sd()),
        "ap_mean": _r(result.mean("average_precision")),
        "recall_at_risk": _r(result.mean("recall_at_risk")),
        "brier_mean": _r(result.mean("brier")),
    }


def _raw_features(longitudinal: pd.DataFrame) -> dict[str, dict[str, int]]:
    """T31: students with a recorded value of each raw-only assessment, by time."""
    table = loader.raw_assessment_availability(longitudinal)
    key = {label: label.replace("t=", "t").replace(".", "_") for label in table.index}
    return {
        column: {key[label]: int(table.loc[label, column]) for label in table.index}
        for column in loader.RAW_ONLY_ASSESSMENTS
    }


def _maskmlp(
    results: dict[str, evaluate.CVResult], frame: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """T32: what pre-training adds over the ablation, and whether it collapsed."""
    effects = maskmlp_study.pretraining_effects(
        results, n_boot=config["bootstrap"], seed=config["seed"]
    )
    found = maskmlp_study.diagnostics(frame, config["target"], seed=config["seed"])
    return {
        "pretraining_effect": {name: _paired(c, name) for name, c in effects.items()},
        "collapse": {
            name: {
                "pair_cosine": _r(d["pair_cosine"]),
                "pretrain_loss_first": _r(d["pretrain_loss_first"]),
                "pretrain_loss_last": _r(d["pretrain_loss_last"]),
            }
            for name, d in found.items()
        },
        "blocks": found["masked_mlp_blocks"]["blocks"],
    }


def _gain_regression(
    frame: pd.DataFrame, longitudinal: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """T30: ridge on the raw gain against the classifier, same folds."""
    target = config["target"]
    X, _, _ = split.features_and_target(frame, target)
    gain_regression.assert_no_late_timepoint_leakage(X, frame[schema.STUDENT_ID], longitudinal)
    gain = gain_regression.build_gain_target(
        frame, longitudinal, measure=schema.BASELINE_OF_TARGET[target]
    )
    result = gain_regression.evaluate_gain_regression(
        frame,
        gain,
        target,
        strategy=config["strategy"],
        n_folds=config["n_folds"],
        repeats=config["repeats"],
        seed=config["seed"],
        n_boot=config["bootstrap"],
    )

    def scores(cv: evaluate.CVResult) -> dict[str, float]:
        return {
            "auc_mean": _r(cv.mean()),
            "auc_sd": _r(cv.sd()),
            "ap_mean": _r(cv.mean("average_precision")),
            "accuracy_at_cut": _r(cv.mean("accuracy")),
        }

    regressor = scores(result.regressor)
    for metric in ("rmse", "mae", "r2"):
        regressor[f"{metric}_mean"] = _r(result.mean(metric))
        regressor[f"{metric}_sd"] = _r(result.sd(metric))
    return {
        "threshold": _r(result.threshold),
        "classifier": scores(result.classifier),
        "regressor": regressor,
        "regressor_vs_classifier": _paired(result.comparison, result.regressor.name),
    }


def _group_key(group: str) -> str:
    return group[:-2] if group.endswith(".0") else group


def _fairness(
    logistic: evaluate.CVResult, frame: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """T34: the reference model's out-of-fold scores, slice by slice."""
    table = fairness.slice_table(
        logistic, frame, config["target"], n_boot=config["bootstrap"], seed=config["seed"]
    )
    keep = (
        "n",
        "positive_rate",
        "auc",
        "auc_gap_vs_rest",
        "auc_gap_low",
        "auc_gap_high",
        "recall_at_risk",
        "recall_gap_vs_rest",
        "recall_gap_low",
        "recall_gap_high",
    )
    out: dict[str, Any] = {}
    for row in table.to_dict("records"):
        out.setdefault(row["slice"], {})[_group_key(row["group"])] = {
            k: int(row[k]) if k == "n" else _r(row[k]) for k in keep
        }
    return out


def _paper_replication(
    analysis: pd.DataFrame,
    config: dict[str, Any],
    progress: Callable[[str], None],
    models: tuple[str, ...] = paper_replication.PAPER_MODELS,
) -> dict[str, Any]:
    """T35: the paper's five Table-1 models under its protocol, both tasks, both splits."""
    out: dict[str, Any] = {}
    for target in paper_replication.TASKS:
        frame, _ = clean.prepare(analysis, target)
        frame, _ = loader.join_school_meta(frame)
        for strategy in paper_replication.STRATEGIES:
            progress(f"paper replication (T35): {target}, {strategy}-split ...")
            run = paper_replication.run(
                frame,
                target,
                strategy=strategy,
                models=models,
                n_folds=config["n_folds"],
                repeats=config["repeats"],
                seed=config["seed"],
                n_boot=config["bootstrap"],
            )
            cell: dict[str, Any] = {
                model: {
                    "accuracy_mean": _r(run.results[model].mean("accuracy")),
                    "accuracy_sd": _r(run.results[model].sd("accuracy")),
                    "average_precision": _r(run.results[model].mean("average_precision")),
                    "average_precision_sd": _r(run.results[model].sd("average_precision")),
                }
                for model in models
            }
            cell["freelunch"] = _paired(run.ap_comparison, run.results["logistic_freelunch"].name)
            out.setdefault(target, {})[strategy] = cell
    return out


def _explanations(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """T33: SHAP against held-out permutation importance for the reference model."""
    from . import shap_explain

    target = config["target"]
    shap_result = shap_explain.run(frame, target, seed=config["seed"], plot=False, students=False)
    permutation = interpret.run(
        frame,
        target,
        config["reference"],
        strategy=config["strategy"],
        n_folds=config["n_folds"],
        repeats=config["explain_repeats"],
        seed=config["seed"],
    )
    agreement = shap_explain.compare_with_permutation(shap_result.summary, permutation.table)
    return {
        "spearman_rho": _r(agreement["spearman_rho"]),
        "shap_top": [str(f) for f in shap_result.summary.index[:5]],
        "permutation_top": [str(f) for f in permutation.table.index[:5]],
        "shifts": agreement["shifts"],
        "noisy": agreement["noisy"],
    }


def _missing_extras() -> list[str]:
    """Extras the record needs that will not import here; says why if installed."""
    missing = []
    for module, extra in REQUIRED_EXTRAS.items():
        problem = zoo.load_problem(module)
        if problem == "not installed":
            missing.append(f"{extra} ({module})")
        elif problem:
            missing.append(f"{extra} ({module}: {problem})")
    return sorted(missing)


def run(
    config: dict[str, Any] | None = None,
    *,
    models: tuple[str, ...] = CANONICAL_MODELS,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Re-derive every gated number from the pinned data."""
    config = dict(config or CANONICAL)
    status = sources.status(paths.RAW)
    wrong = {name: state for name, state in status.items() if state != "ok"}
    if wrong:
        raise ReproductionError(
            f"the data in data/raw does not match the pinned commit {sources.COMMIT[:7]}: "
            f"{wrong}. Run `make data`."
        )
    missing = _missing_extras()
    if missing:
        hint = f" {zoo.OPENMP_HINT}." if any("cannot" in m for m in missing) else ""
        raise ReproductionError(
            f"the canonical record needs the optional extras {missing}. Run `make install`.{hint}"
        )
    analysis = pd.read_csv(paths.ANALYSIS_CSV)
    longitudinal = pd.read_csv(paths.LONGITUDINAL_CSV)
    return derive(analysis, longitudinal, config, models=models, progress=progress)


def derive(
    analysis: pd.DataFrame,
    longitudinal: pd.DataFrame,
    config: dict[str, Any],
    *,
    models: tuple[str, ...] = CANONICAL_MODELS,
    paper_models: tuple[str, ...] = paper_replication.PAPER_MODELS,
    explain: bool = True,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Every gated number from the two published tables (and MetaData.csv).

    `run()` is the gate: pinned data, canonical config, every model. The
    narrower arguments exist so tests can drive this on synthetic tables.
    """
    target = config["target"]
    frame, _ = clean.prepare(analysis, target)

    progress("label rule (F1) ...")
    rules = labels.derive_rules(analysis, longitudinal)

    progress(
        f"model comparison (F8): {len(models)} models, {config['n_folds']} folds x "
        f"{config['repeats']} repeats ..."
    )
    results, _ = evaluate.run_models(
        frame,
        target,
        list(models),
        strategy=config["strategy"],
        n_folds=config["n_folds"],
        repeats=config["repeats"],
        seed=config["seed"],
    )
    reference = config["reference"]
    comparisons = evaluate.compare_to_reference(
        results, reference, n_boot=config["bootstrap"], seed=config["seed"]
    )
    versus = {}
    for c in comparisons:
        other = c.worse if c.better == reference else c.better
        versus[other] = _paired(c, other)

    progress(
        f"deployed model (T27): {config['bundle_model']}, {config['bundle_repeats']} repeats ..."
    )
    bundle = persist.train_bundle(
        frame,
        target,
        config["bundle_model"],
        strategy=config["strategy"],
        n_folds=config["n_folds"],
        repeats=config["bundle_repeats"],
        seed=config["seed"],
        data_info={"source": "real"},
    )

    progress("raw-file assessments (T31) ...")
    raw = _raw_features(longitudinal)
    progress("MaskMLP pre-training (T32) ...")
    masked = _maskmlp(results, frame, config)
    progress("gain regression (T30) ...")
    gain = _gain_regression(frame, longitudinal, config)
    progress("fairness slices (T34) ...")
    slices = _fairness(results[reference], frame, config)
    replication = _paper_replication(analysis, config, progress, paper_models)
    explanations: dict[str, Any] = {}
    if explain:
        progress("SHAP against permutation importance (T33) ...")
        explanations = _explanations(frame, config)

    return {
        "format": FORMAT,
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "system": platform.system(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "data": {"commit": sources.COMMIT, "sha256": dict(sources.SHA256)},
        "label_rule": {
            t: {"threshold": _r(r["threshold"]), "accuracy": _r(r["accuracy"]), "n": r["n"]}
            for t, r in rules.items()
        },
        "model_comparison": {
            "models": {name: _metrics(result) for name, result in results.items()},
            "vs_reference": versus,
        },
        "deployed_model": {
            "auc_mean": _r(bundle.metadata["cv"]["auc_mean"]),
            "auc_sd": _r(bundle.metadata["cv"]["auc_sd"]),
        },
        "raw_features": raw,
        "maskmlp": masked,
        "gain_regression": gain,
        "fairness": slices,
        "paper_replication": replication,
        "explanations": explanations,
    }


def _flatten(tree: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for key, value in tree.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from _flatten(value, path)
        else:
            yield path, value


@dataclass(frozen=True)
class Check:
    key: str
    expected: Any
    actual: Any
    # Agrees within tolerance (or exactly, for non-floats).
    within: bool
    # False for a platform-dependent number on another platform: a miss is
    # reported, and does not fail the run.
    gated: bool = True

    @property
    def ok(self) -> bool:
        return self.within or not self.gated

    def line(self) -> str:
        mark = "ok  " if self.within else ("FAIL" if self.gated else "info")
        if isinstance(self.expected, float) and isinstance(self.actual, float):
            delta = self.actual - self.expected
            return f"  {mark} {self.key}: {self.expected:.6f} → {self.actual:.6f} ({delta:+.1e})"
        return f"  {mark} {self.key}: {self.expected!r} → {self.actual!r}"


def compare(
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    tolerance: float = TOLERANCE,
    strict: bool = True,
) -> tuple[list[Check], list[str]]:
    """(checks, unrecorded keys). Floats within `tolerance`; everything else exact.

    With strict False (another platform), a platform-dependent number that
    disagrees is reported (gated=False) instead of failing.
    """
    if actual.get("config") != expected.get("config"):
        raise ReproductionError(
            "the canonical configuration differs from the recorded one, so the numbers "
            "are not comparable. Re-record deliberately with `ecri reproduce --write`."
        )
    want = {k: v for s in COMPARED for k, v in _flatten({s: expected.get(s, {})})}
    got = {k: v for s in COMPARED for k, v in _flatten({s: actual.get(s, {})})}

    checks = []
    for key, value in want.items():
        found = got.get(key)
        if found is None:
            ok = False
        elif isinstance(value, bool) or isinstance(found, bool):
            ok = value == found
        elif isinstance(value, int | float) and isinstance(found, int | float):
            ok = abs(float(found) - float(value)) <= tolerance
        else:
            ok = value == found
        gated = strict or not platform_dependent(key, value)
        checks.append(Check(key, value, found, ok, gated))
    unrecorded = sorted(set(got) - set(want))
    return checks, unrecorded


def platform_dependent(key: str, value: Any) -> bool:
    """A number gated only on the recording platform: a thresholded count, or
    anything from a platform-dependent model. Verdicts and lists are never."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    parts = key.split(".")
    return parts[-1] in THRESHOLDED or not PLATFORM_DEPENDENT_MODELS.isdisjoint(parts)


def same_platform(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Same CPU architecture and, when the record names one, the same OS."""
    now, then = actual.get("environment", {}), expected.get("environment", {})
    keys = ("machine", "system") if "system" in then else ("machine",)
    return all(now.get(k) == then.get(k) for k in keys)


def load_expected(path: Path = EXPECTED_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise ReproductionError(f"no record at {paths.rel(path)}; create one with --write")
    return json.loads(path.read_text())


def write_expected(record: dict[str, Any], path: Path = EXPECTED_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


# ── the README results block ────────────────────────────────────────────────


def _signed(x: float) -> str:
    return f"{x:+.3f}".replace("-", "−")


def readme_block(record: dict[str, Any]) -> str:
    """The README's results table, rendered from the record and nothing else."""
    cfg = record["config"]
    comparison = record["model_comparison"]
    models = comparison["models"]
    versus = comparison["vs_reference"]
    reference = cfg["reference"]
    ordered = sorted(models, key=lambda m: -models[m]["auc_mean"])

    lines = [
        README_START,
        f"{len(models)} models, {cfg['n_folds']}-fold {cfg['strategy']}-disjoint CV repeated "
        f"{cfg['repeats']} times, ROC-AUC on out-of-fold predictions, Word Identification "
        "target. Intervals are a paired bootstrap over students with the folds held fixed "
        f"({cfg['bootstrap']:,} resamples).",
        "",
        f"| Model | AUC | vs {DISPLAY.get(reference, reference).lower()}, 95% CI |",
        "|---|---|---|",
    ]
    for name in ordered:
        label = DISPLAY.get(name, name)
        auc = f"{models[name]['auc_mean']:.3f} ± {models[name]['auc_sd']:.3f}"
        if name == reference:
            lines.append(f"| **{label}** | **{auc}** | — |")
            continue
        v = versus[name]
        verdict = (
            "within noise"
            if not v["decisive"]
            else ("**worse**" if v["delta"] < 0 else "**better**")
        )
        lines.append(
            f"| {label} | {auc} | {_signed(v['delta'])} "
            f"[{_signed(v['ci_low'])}, {_signed(v['ci_high'])}] · {verdict} |"
        )
    lines += [
        "",
        f"*Generated from [`results/expected.json`](results/expected.json) by `ecri readme`. "
        f"`make reproduce` re-derives every number from the pinned data and fails if any "
        f"moves by more than {TOLERANCE:g}.*",
        README_END,
    ]
    return "\n".join(lines)


def render_readme(readme: str, record: dict[str, Any]) -> str:
    if README_START not in readme or README_END not in readme:
        raise ReproductionError(f"README has no {README_START} … {README_END} block")
    head, rest = readme.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    return head + readme_block(record) + tail
