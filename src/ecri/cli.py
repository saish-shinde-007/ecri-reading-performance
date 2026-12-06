"""ECRI early-reading analysis: one subcommand per step, from `check` to `report`."""

from __future__ import annotations

import argparse
import contextlib
import sys
import warnings

import pandas as pd

from . import (
    calibrate,
    clean,
    eda,
    evaluate,
    gain_regression,
    interpret,
    loader,
    paths,
    schema,
    split,
)
from .config import Config, load_config
from .models import zoo
from .models.baselines import results_table, run_baselines
from .report import to_markdown


def _load(config: Config, *, allow_synthetic: bool = True) -> loader.Dataset:
    dataset = loader.load_analysis(
        n_synthetic=config.synthetic_rows, seed=config.seed, allow_synthetic=allow_synthetic
    )
    print(f"data: {dataset.describe()}")
    return dataset


def cmd_synth(config: Config, args: argparse.Namespace) -> int:
    """Write a synthetic analysis table to data/interim for inspection."""
    from . import datagen

    paths.ensure_dirs()
    frame = datagen.generate_frame(n_rows=args.rows or config.synthetic_rows, seed=config.seed)
    if args.features_only:
        # A valid `ecri rank` input — identifier plus model inputs, no outcomes —
        # drawn from the students the model is for: those with a baseline on
        # the target's own measure. Everyone else is out of scope (F15).
        key = schema.BASELINE_OF_TARGET[config.target]
        in_scope = frame[frame[key].notna()]
        columns = [schema.STUDENT_ID] + [c for c in schema.FEATURES if c in frame.columns]
        out = paths.INTERIM / "synthetic_rank_input.csv"
        in_scope[columns].to_csv(out, index=False)
        print(
            f"wrote {paths.rel(out)}: {len(in_scope):,} students with a baseline {key} "
            f"(who the model is for, F15) x {len(columns) - 1} inputs"
        )
        return 0
    out = paths.INTERIM / "synthetic_ECRIDataSet.csv"
    frame.to_csv(out, index=False)
    labelled = frame[frame[config.target].notna()]
    print(f"wrote {paths.rel(out)}: {frame.shape[0]:,} rows x {frame.shape[1]} cols")
    print(
        f"  labelled: {len(labelled):,} ({len(labelled) / len(frame):.1%}), "
        f"positive rate {labelled[config.target].mean():.3f}"
    )
    return 0


def cmd_check(config: Config, args: argparse.Namespace) -> int:
    """Validate whatever data is available against the contract."""
    dataset = _load(config)
    loader.validate(dataset.frame)
    frame, report = clean.prepare(
        dataset.frame, config.target, max_missing_rate=config.max_missing_rate
    )
    print(report.summary())
    X, y, groups = split.features_and_target(frame, config.target)
    print(
        f"contract OK: {X.shape[1]} features, {len(y)} labelled rows, "
        f"{0 if groups is None else groups.nunique()} schools"
    )
    print("leakage guard: passed")
    return 0


def cmd_eda(config: Config, args: argparse.Namespace) -> int:
    dataset = _load(config)
    result = eda.run(dataset.frame, config.target, source=dataset.source)
    print(f"\n{result.target_balance.to_string()}\n")
    print("top associations:")
    print(result.associations.head(8).to_string())
    print(f"\nwrote reports/eda.md and {len(result.figures)} figure(s)")
    return 0


def cmd_baseline(config: Config, args: argparse.Namespace) -> int:
    dataset = _load(config)
    frame, report = clean.prepare(
        dataset.frame, config.target, max_missing_rate=config.max_missing_rate
    )
    print(report.summary())

    repeats = max(1, args.repeats)
    collected: dict[str, list[float]] = {}
    tables: list[pd.DataFrame] = []
    for i in range(repeats):
        seed = config.seed + i
        current = split.make_split(
            frame,
            config.target,
            strategy=config.split.strategy,
            test_size=config.split.test_size,
            seed=seed,
        )
        if i == 0:
            print(current.describe())
        results = run_baselines(current, seed=seed)
        tables.append(results_table(results))
        for r in results:
            collected.setdefault(r.name, []).append(r.metrics.roc_auc)
            if r.warning:
                print(f"  WARNING [{r.name}] {r.warning}")

    shown = [
        "roc_auc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "recall_at_risk",
        "brier",
    ]
    if repeats == 1:
        print(f"\n{tables[0][shown].round(3).to_string()}")
    else:
        summary = pd.DataFrame(
            {
                "auc_mean": {k: pd.Series(v).mean() for k, v in collected.items()},
                "auc_sd": {k: pd.Series(v).std() for k, v in collected.items()},
                "auc_min": {k: min(v) for k, v in collected.items()},
                "auc_max": {k: max(v) for k, v in collected.items()},
            }
        ).sort_values("auc_mean", ascending=False)
        print(f"\nROC-AUC over {repeats} {config.split.strategy}-splits:")
        print(summary.round(3).to_string())

    paths.ensure_dirs()
    out = paths.REPORTS / "baselines.md"
    out.write_text(
        f"# Baselines\n\nSource: **{dataset.source}** data. Target: `{config.target}`. "
        f"Split: `{config.split.strategy}`, {repeats} repeat(s).\n\n"
        + to_markdown(tables[0][shown].round(3))
        + "\n\n(First split shown; see stdout for the multi-split spread.)\n"
    )
    print(f"\nwrote {paths.rel(out)}")
    return 0


def _prepared(config: Config) -> tuple[pd.DataFrame, loader.Dataset]:
    dataset = _load(config)
    frame, report = clean.prepare(
        dataset.frame, config.target, max_missing_rate=config.max_missing_rate
    )
    print(report.summary())
    return frame, dataset


def cmd_raw_features(config: Config, args: argparse.Namespace) -> int:
    """When the raw file's two extra assessments were measured (T31, F17)."""
    if not paths.LONGITUDINAL_CSV.is_file():
        print(f"{paths.rel(paths.LONGITUDINAL_CSV)} not found; run `make data`", file=sys.stderr)
        return 2
    raw = pd.read_csv(paths.LONGITUDINAL_CSV)
    table = loader.raw_assessment_availability(raw)
    at_baseline = int(table.loc["t=0", list(loader.RAW_ONLY_ASSESSMENTS)].sum())
    verdict = (
        "Neither was measured at t=0, so there is nothing to join: a t=0 join adds two "
        "empty columns. Both appear only at t=1 and later, which is outcome time, so "
        "they can never be model inputs."
        if at_baseline == 0
        else f"{at_baseline} t=0 values exist; re-open T31."
    )
    print("students with a recorded value, by raw-file time point:")
    print(table.to_string())
    print(verdict)
    paths.ensure_dirs()
    out = paths.REPORTS / "raw_features.md"
    out.write_text(
        "# Raw-file assessments missing from the analysis table\n\n"
        f"`{paths.LONGITUDINAL_CSV.name}` has two assessments the analysis table drops: "
        "`SAwsS` (Stanford word study) and `SArcS` (Stanford reading comprehension). "
        "Students with a recorded value at each time point:\n\n"
        + to_markdown(table)
        + f"\n\n{verdict}\n"
    )
    print(f"wrote {paths.rel(out)}")
    return 0


def cmd_maskmlp(config: Config, args: argparse.Namespace) -> int:
    """MaskMLP against logistic, the plain MLP, and its own no-pre-training ablation."""
    from . import maskmlp_study

    frame, dataset = _prepared(config)
    results, _ = evaluate.run_models(
        frame,
        config.target,
        list(maskmlp_study.NAMES),
        strategy=config.split.strategy,
        n_folds=config.split.n_folds,
        repeats=args.repeats,
        seed=config.seed,
    )
    table = evaluate.results_table(results)
    print(f"\n{table.round(3).to_string()}")
    versus_logistic = evaluate.compare_to_reference(
        results, "logistic", n_boot=args.bootstrap, seed=config.seed
    )
    effects = maskmlp_study.pretraining_effects(results, n_boot=args.bootstrap, seed=config.seed)
    found = maskmlp_study.diagnostics(frame, config.target, seed=config.seed)
    for comparison in [*versus_logistic, *effects.values()]:
        print(f"  {comparison.summary()}")
    diagnostic_lines = [
        f"- `{name}`: cosine loss {d['pretrain_loss_first']:.3f} → "
        f"{d['pretrain_loss_last']:.4f}; mean cosine between different students' "
        f"embeddings after pre-training **{d['pair_cosine']:.3f}**"
        + (
            "; co-missing blocks: "
            + ", ".join("{" + ", ".join(f"`{c}`" for c in b) + "}" for b in d["blocks"])
            if d["blocks"]
            else ""
        )
        for name, d in found.items()
    ]
    print("\n".join(diagnostic_lines))
    paths.ensure_dirs()
    out = paths.REPORTS / "maskmlp.md"
    out.write_text(
        f"# MaskMLP comparison\n\nSource: **{dataset.source}** data. Target: "
        f"`{config.target}`. {config.split.n_folds} folds x {args.repeats} repeats, "
        f"`{config.split.strategy}`-split.\n\n"
        + to_markdown(table.round(3))
        + "\n\n## Paired against `logistic`\n\n"
        + "\n".join(f"- {c.summary()}" for c in versus_logistic)
        + "\n\n## What pre-training adds (against the same network without it)\n\n"
        + "\n".join(f"- {c.summary()}" for c in effects.values())
        + "\n\n## Pre-training on every labelled student, once\n\n"
        + "\n".join(diagnostic_lines)
        + "\n"
    )
    print(f"wrote {paths.rel(out)}")
    return 0


def _verdict(low: float, high: float, better: str, worse: str) -> str:
    if low > 0:
        return f"{better} clears noise"
    if high < 0:
        return f"{worse} clears noise"
    return "within noise"


def cmd_gain_regression(config: Config, args: argparse.Namespace) -> int:
    """Predict the raw t=0 to t=1 gain and rank by it, against the classifier."""
    frame, dataset = _prepared(config)
    if not paths.LONGITUDINAL_CSV.is_file():
        print(f"{paths.rel(paths.LONGITUDINAL_CSV)} not found; run `make data`", file=sys.stderr)
        return 2
    raw = pd.read_csv(paths.LONGITUDINAL_CSV)
    measure = schema.BASELINE_OF_TARGET[config.target]
    X, _, _ = split.features_and_target(frame, config.target)
    gain_regression.assert_no_late_timepoint_leakage(X, frame[schema.STUDENT_ID], raw)
    gain = gain_regression.build_gain_target(frame, raw, measure=measure)
    result = gain_regression.evaluate_gain_regression(
        frame,
        gain,
        config.target,
        strategy=config.split.strategy,
        n_folds=config.split.n_folds,
        repeats=args.repeats,
        seed=config.seed,
        n_boot=args.bootstrap,
    )
    delta, low, high = result.ridge_minus_logistic()
    verdict = _verdict(low, high, "ridge", "logistic")
    rows = []
    for label, cv in (
        ("Direct classification (logistic)", result.classifier),
        ("Ridge on the gain, ranked by predicted gain", result.regressor),
    ):
        rows.append(
            f"| {label} | {cv.mean():.3f} ± {cv.sd():.3f} | "
            f"{cv.mean('average_precision'):.3f} | {cv.mean('accuracy'):.3f} |"
        )
    fit = (
        f"RMSE {result.mean('rmse'):.2f} ± {result.sd('rmse'):.2f}, "
        f"MAE {result.mean('mae'):.2f} ± {result.sd('mae'):.2f}, "
        f"R² {result.mean('r2'):.3f} ± {result.sd('r2'):.3f}"
    )
    delta = f"ΔAUC {delta:+.3f} [{low:+.3f}, {high:+.3f}] — {verdict}"
    print(f"gain regression fit: {fit}")
    print("\n".join(rows))
    print(f"ridge − logistic: {delta}")
    paths.ensure_dirs()
    out = paths.REPORTS / "gain_regression.md"
    out.write_text(
        f"# Raw gain regression\n\nSource: **{dataset.source}** data. Target: the raw "
        f"`{measure}` gain from t=0 to t=1, used as the target only; the label is "
        f"gain ≥ {result.threshold:g}. {config.split.n_folds} folds x {args.repeats} repeats, "
        f"`{config.split.strategy}`-split: the model comparison's own fold plan, so the "
        "classifier row is the model-comparison logistic.\n\n"
        "| Model | ROC-AUC | AP | Accuracy at the cut |\n|---|---|---|---|\n"
        + "\n".join(rows)
        + f"\n\nRegression fit, out of fold: {fit}.\n\n"
        f"Paired bootstrap over students ({args.bootstrap:,} resamples), ridge − logistic: "
        f"**{delta}**.\n"
    )
    print(f"wrote {paths.rel(out)}")
    return 0


def _model_names(requested: str | None) -> list[str]:
    available = zoo.available_models()
    if not requested:
        names = list(zoo.BY_NAME)
    else:
        names = [n.strip() for n in requested.split(",") if n.strip()]
        unknown = [n for n in names if n not in zoo.BY_NAME]
        if unknown:
            raise SystemExit(f"unknown model(s): {unknown}; known: {sorted(zoo.BY_NAME)}")
    skipped = [n for n in names if n not in available]
    if skipped:
        print(zoo.unavailable_note(skipped))
    names = [n for n in names if n in available]
    if not names:
        raise SystemExit("no models available to run")
    return names


def cmd_cv(config: Config, args: argparse.Namespace) -> int:
    """Cross-validate several models on one shared fold plan and compare them."""
    frame, dataset = _prepared(config)
    names = _model_names(args.models)
    print(
        f"cross-validating {len(names)} model(s): {config.split.n_folds} folds x "
        f"{args.repeats} repeats, {config.split.strategy}-split"
    )

    results, plan = evaluate.run_models(
        frame,
        config.target,
        names,
        strategy=config.split.strategy,
        n_folds=config.split.n_folds,
        repeats=args.repeats,
        seed=config.seed,
    )
    table = evaluate.results_table(results)
    print(f"\n{table.round(3).to_string()}")

    for note in evaluate.warnings_for(results):
        print(f"  WARNING {note}")

    reference = args.reference if args.reference in results else table.index[-1]
    comparisons = evaluate.compare_to_reference(
        results, reference, n_boot=args.bootstrap, seed=config.seed
    )
    print(f"\npaired against `{reference}`, 95% bootstrap over students:")
    for comparison in comparisons:
        print(f"  {comparison.summary()}")

    decisive = [c for c in comparisons if c.decisive]
    print(
        f"\n{len(decisive)} of {len(comparisons)} difference(s) clear noise." if comparisons else ""
    )

    paths.ensure_dirs()
    out = paths.REPORTS / "model_comparison.md"
    lines = [
        "# Model comparison",
        "",
        f"Source: **{dataset.source}** data. Target: `{config.target}`. "
        f"Split: `{config.split.strategy}`, {config.split.n_folds} folds x "
        f"{args.repeats} repeats.",
        "",
        "AUC is computed on out-of-fold predictions pooled per repeat; "
        "`auc_sd` is the spread across repeats.",
        "",
        to_markdown(table.round(3)),
        "",
        f"## Paired against `{reference}`",
        "",
        "Bootstrap over students, folds held fixed. A difference is only a "
        "ranking when the interval excludes zero.",
        "",
        *[f"- {c.summary()}" for c in comparisons],
        "",
    ]
    out.write_text("\n".join(lines))
    print(f"wrote {paths.rel(out)}")
    return 0


def cmd_impute(config: Config, args: argparse.Namespace) -> int:
    """Compare imputation strategies for one estimator on shared folds."""
    frame, dataset = _prepared(config)
    print(f"comparing imputation strategies under `{args.base}`")
    results, _ = evaluate.compare_imputation(
        frame,
        config.target,
        base=args.base,
        strategy=config.split.strategy,
        n_folds=config.split.n_folds,
        repeats=args.repeats,
        seed=config.seed,
    )
    table = evaluate.results_table(results)
    print(f"\n{table.round(3).to_string()}")

    reference = "median+indicator"
    comparisons = evaluate.compare_to_reference(
        results, reference, n_boot=args.bootstrap, seed=config.seed
    )
    print(f"\npaired against `{reference}`:")
    for comparison in comparisons:
        print(f"  {comparison.summary()}")
    decisive = [c for c in comparisons if c.decisive]
    verdict = "matters here" if decisive else "does not matter here"
    print(
        f"\n{len(decisive)} of {len(comparisons)} difference(s) clear noise — "
        f"imputation choice {verdict}."
    )

    paths.ensure_dirs()
    out = paths.REPORTS / "imputation.md"
    out.write_text(
        f"# Imputation comparison\n\nSource: **{dataset.source}** data. "
        f"Estimator: `{args.base}`. Target: `{config.target}`. "
        f"{config.split.n_folds} folds x {args.repeats} repeats, "
        f"`{config.split.strategy}`-split.\n\n"
        + to_markdown(table.round(3))
        + f"\n\n## Paired against `{reference}`\n\n"
        + "\n".join(f"- {c.summary()}" for c in comparisons)
        + "\n"
    )
    print(f"wrote {paths.rel(out)}")
    return 0


def cmd_importance(config: Config, args: argparse.Namespace) -> int:
    """Permutation importance on held-out folds, for one or two models."""
    frame, dataset = _prepared(config)
    names = _model_names(args.models)
    results = {}
    for name in names:
        print(f"permuting features under `{name}`...")
        results[name] = interpret.run(
            frame,
            config.target,
            name,
            strategy=config.split.strategy,
            n_folds=config.split.n_folds,
            repeats=args.repeats,
            seed=config.seed,
        )
        table = results[name].table
        print(f"\n{results[name].summary(args.top)}")
        keepers = list(interpret.meaningful(table).index)
        print(f"  above noise ({len(keepers)} of {len(table)}): {', '.join(keepers) or 'none'}")

    if len(results) >= 2:
        first, second = list(results)[:2]
        rho = interpret.agreement(results[first].table, results[second].table)
        print(f"\nrank agreement {first} vs {second}: Spearman rho = {rho:.3f}")

    paths.ensure_dirs()
    out = paths.REPORTS / "importance.md"
    lines = [
        "# Permutation importance",
        "",
        f"Source: **{dataset.source}** data. Target: `{config.target}`. "
        f"Held-out folds, `{config.split.strategy}`-split, "
        f"{config.split.n_folds} folds x {args.repeats} repeats.",
        "",
        "Each number is the drop in held-out ROC-AUC when that raw column is "
        "shuffled. A mean smaller than its SD is noise.",
        "",
    ]
    for name, result in results.items():
        lines += [
            f"## {name}",
            "",
            to_markdown(result.table.round(4)),
            "",
            f"![importance]({result.figure})",
            "",
        ]
    out.write_text("\n".join(lines))
    print(f"wrote {paths.rel(out)}")
    return 0


def cmd_explain(config: Config, args: argparse.Namespace) -> int:  # pragma: no cover
    """Write SHAP global and per-student explanations for logistic regression."""
    frame, dataset = _prepared(config)
    from . import shap_explain

    result = shap_explain.run(frame, config.target, seed=config.seed, top=args.top)
    permutation = interpret.run(
        frame,
        config.target,
        "logistic",
        strategy=config.split.strategy,
        n_folds=config.split.n_folds,
        repeats=args.repeats,
        seed=config.seed,
    )
    agreement = shap_explain.compare_with_permutation(result.summary, permutation.table)
    rho = agreement["spearman_rho"]
    shift_lines = "\n".join(
        f"- {shap_explain.describe_shift(shift)}" for shift in agreement["shifts"]
    )
    noisy = ", ".join(f"`{f}`" for f in agreement["noisy"]) or "none"
    paths.ensure_dirs()
    student_path = paths.REPORTS / "shap_students.csv"
    result.students.to_csv(student_path, index=False)
    out = paths.REPORTS / "shap.md"
    out.write_text(
        f"# SHAP explanations — logistic\n\nSource: **{dataset.source}** data. "
        f"Target: `{config.target}`. SHAP values are in model log-odds units.\n\n"
        f"Global expected log-odds: `{result.expected_logit:.4f}`.\n\n"
        f"![SHAP summary]({result.figure})\n\n"
        "## Global ranking\n\n" + to_markdown(result.summary.round(4)) + "\n\n"
        f"Permutation agreement (Spearman ρ): **{rho:.3f}**.\n\n"
        "The rankings answer different questions: SHAP measures each feature's "
        "average contribution in the fitted model, while permutation importance "
        "measures the held-out AUC drop after shuffling a raw column. Correlated "
        "inputs can share credit under SHAP, and a permutation drop only counts when "
        "shuffling the column changes the held-out ranking. The largest rank shifts "
        "in this run were:\n\n"
        f"{shift_lines}\n\n"
        f"Permutation drops within noise of zero (SD at least the mean drop): {noisy}. "
        "A rank shift onto one of these is not evidence either way.\n\n"
        f"Per-student long-form explanations: `{paths.rel(student_path)}`.\n"
    )
    print(f"SHAP/permutation Spearman rho: {rho:.3f}")
    print(f"wrote {paths.rel(out)} and {paths.rel(student_path)}")
    return 0


def cmd_fairness(config: Config, args: argparse.Namespace) -> int:
    """Measure out-of-fold AUC and at-risk recall across required slices."""
    frame, dataset = _prepared(config)
    from . import fairness

    if "FreeLunch" not in loader.join_school_meta(frame)[0]:
        raise FileNotFoundError("MetaData.csv is required for the free-lunch fairness slice")
    # The shipped feature set: school context labels the slices and never
    # reaches the model (F13). The join happens inside slice_table.
    results, _ = evaluate.run_models(
        frame,
        config.target,
        ["logistic"],
        strategy=config.split.strategy,
        n_folds=config.split.n_folds,
        repeats=args.repeats,
        seed=config.seed,
    )
    table = fairness.slice_table(
        results["logistic"], frame, config.target, n_boot=args.bootstrap, seed=config.seed
    )
    paths.ensure_dirs()
    csv_path = paths.REPORTS / "fairness_slices.csv"
    table.to_csv(csv_path, index=False)
    out = paths.REPORTS / "fairness.md"
    notable = table[
        (table["auc_gap_verdict"] == "gap clears noise")
        | (table["recall_gap_verdict"] == "gap clears noise")
    ]
    verdict = (
        "No subgroup gap cleared its bootstrap noise interval."
        if notable.empty
        else f"{len(notable)} subgroup gap(s) cleared noise; see the table below."
    )
    out.write_text(
        f"# Fairness slices — logistic\n\nSource: **{dataset.source}** data. "
        f"Target: `{config.target}`. {config.split.n_folds} folds x {args.repeats} "
        f"repeats, `{config.split.strategy}` split. Intervals are 95% bootstrap "
        "intervals over students within each slice.\n\n"
        f"{verdict}\n\n"
        + to_markdown(table.round(3))
        + f"\n\nMachine-readable output: `{paths.rel(csv_path)}`.\n"
    )
    print(table.round(3).to_string(index=False))
    print(f"\n{verdict}\nwrote {paths.rel(out)} and {paths.rel(csv_path)}")
    return 0


def cmd_calibrate(config: Config, args: argparse.Namespace) -> int:
    """Reliability curves and a cost-justified threshold for one model."""
    frame, dataset = _prepared(config)
    name = args.model
    if name not in zoo.available_models():
        raise SystemExit(f"model {name!r} is not available")

    results, _ = evaluate.run_models(
        frame,
        config.target,
        [name],
        strategy=config.split.strategy,
        n_folds=config.split.n_folds,
        repeats=args.repeats,
        seed=config.seed,
    )
    result = results[name]
    y_true, scores = result.y_true, result.mean_scores

    calibrators, choice, sweep, figure = calibrate.report(
        y_true, scores, name, cost_ratio=args.cost_ratio
    )
    print(f"\nout-of-fold AUC {result.mean():.3f} ± {result.sd():.3f}")
    print("\ncalibration (fitted and scored on the same out-of-fold predictions,")
    print("so these are an upper bound — they show whether calibration is broken):")
    for cal in calibrators.values():
        print(f"  {cal.method:9s} Brier {cal.brier:.4f}  mean |gap| {cal.calibration_error:.4f}")

    print(f"\nthreshold at {args.cost_ratio:g}:1 (missing an at-risk child : a false flag)")
    print(f"  {choice.summary()}")
    at_default = calibrate.metrics_at(y_true, scores, 0.5)
    at_chosen = calibrate.metrics_at(y_true, scores, choice.threshold)
    print(
        f"  at 0.50          recall(at-risk) {at_default.recall_at_risk:.3f}  "
        f"precision {1 - at_default.fp / max(1, at_default.fp + at_default.tn):.3f}"
    )
    print(f"  at {choice.threshold:.2f}          recall(at-risk) {at_chosen.recall_at_risk:.3f}")
    print(f"\nhow the threshold moves with the cost assumption:\n{sweep.to_string()}")

    paths.ensure_dirs()
    out = paths.REPORTS / "calibration.md"
    out.write_text(
        f"# Calibration and threshold — `{name}`\n\n"
        f"Source: **{dataset.source}** data. Target: `{config.target}`. "
        f"Out-of-fold over {config.split.n_folds} folds x {args.repeats} repeats, "
        f"`{config.split.strategy}`-split. AUC {result.mean():.3f} ± {result.sd():.3f}.\n\n"
        "## Calibration\n\nFitted and scored on the same out-of-fold predictions, so "
        "optimistic by construction. They answer whether calibration is broken, not "
        "what the Brier score is.\n\n"
        + to_markdown(
            pd.DataFrame(
                [
                    {
                        "method": c.method,
                        "brier": round(c.brier, 4),
                        "mean_abs_gap": round(c.calibration_error, 4),
                    }
                    for c in calibrators.values()
                ]
            ).set_index("method")
        )
        + f"\n\n![reliability]({figure})\n\n## Threshold\n\n"
        f"Chosen at a stated cost ratio of {args.cost_ratio:g}:1 — missing a child who "
        "falls short against a second look at a child who was fine. This is an "
        "assumption, not a measurement.\n\n"
        f"- {choice.summary()}\n\n" + to_markdown(sweep) + "\n"
    )
    print(f"\nwrote {paths.rel(out)}")
    return 0


def cmd_school(config: Config, args: argparse.Namespace) -> int:
    """Does school-level context earn its place in the feature set?"""
    frame, dataset = _prepared(config)
    if loader.load_school_meta() is None:
        print("MetaData.csv not in data/raw — nothing to join. See docs/data.md.")
        return 0

    results, _ = evaluate.compare_school_context(
        frame,
        config.target,
        base=args.base,
        strategy=config.split.strategy,
        n_folds=config.split.n_folds,
        repeats=args.repeats,
        seed=config.seed,
    )
    table = evaluate.results_table(results)
    print(f"\n{table.round(3).to_string()}")

    reference = "no_school_context"
    comparisons = evaluate.compare_to_reference(
        results, reference, n_boot=args.bootstrap, seed=config.seed
    )
    print(f"\npaired against `{reference}`:")
    for comparison in comparisons:
        print(f"  {comparison.summary()}")

    poverty = results["plus_freelunch"].mean()
    composition = results["plus_composition"].mean()
    print(
        f"\nracial composition on top of free-lunch rate: "
        f"{composition - poverty:+.3f} AUC — "
        + ("keep it out." if composition <= poverty else "revisit, but see F13.")
    )

    paths.ensure_dirs()
    out = paths.REPORTS / "school_context.md"
    out.write_text(
        f"# School context\n\nSource: **{dataset.source}** data. Estimator: "
        f"`{args.base}`. Target: `{config.target}`. {config.split.n_folds} folds x "
        f"{args.repeats} repeats, `{config.split.strategy}`-split.\n\n"
        + to_markdown(table.round(3))
        + f"\n\n## Paired against `{reference}`\n\n"
        + "\n".join(f"- {c.summary()}" for c in comparisons)
        + "\n"
    )
    print(f"wrote {paths.rel(out)}")
    return 0


def _paper_table(frame: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    """Format numeric replication output without rounding paper values to 3 dp."""
    return frame.map(lambda value: f"{value:.{decimals}f}" if isinstance(value, float) else value)


def cmd_paper_replication(config: Config, args: argparse.Namespace) -> int:
    """Replicate the paper's Table 1 protocol for all five models; re-test free lunch."""
    from . import paper_replication

    dataset = _load(config, allow_synthetic=False)
    targets = schema.TARGETS if args.all_targets else (config.target,)
    models = tuple(
        m for m in paper_replication.PAPER_MODELS if paper_replication.paper_spec(m).available
    )
    skipped = sorted(set(paper_replication.PAPER_MODELS) - set(models))
    if skipped:
        print(zoo.unavailable_note(skipped))
    side_by_side_rows = []
    freelunch_rows = []
    prepared_rows = []

    for target in targets:
        frame, preparation = clean.prepare(
            dataset.frame, target, max_missing_rate=config.max_missing_rate
        )
        frame, added = loader.join_school_meta(frame)
        if "FreeLunch" not in added and "FreeLunch" not in frame:
            raise FileNotFoundError(
                "MetaData.csv is required for the paper-protocol free-lunch re-test"
            )
        prepared_rows.append(f"`{target}`: {preparation.summary()}")
        for strategy in paper_replication.STRATEGIES:
            print(f"  {target}, {strategy}-split: {len(models)} models ...")
            result = paper_replication.run(
                frame,
                target,
                strategy=strategy,
                models=models,
                n_folds=config.split.n_folds,
                repeats=args.repeats,
                seed=config.seed,
                n_boot=args.bootstrap,
            )
            side_by_side_rows.extend(paper_replication.side_by_side(result))
            freelunch_rows.append(paper_replication.freelunch_row(result))

    side_by_side = pd.DataFrame(side_by_side_rows)
    freelunch = pd.DataFrame(freelunch_rows)
    paths.ensure_dirs()
    side_path = paths.REPORTS / "paper_replication.csv"
    freelunch_path = paths.REPORTS / "paper_freelunch.csv"
    side_by_side.to_csv(side_path, index=False)
    freelunch.to_csv(freelunch_path, index=False)

    shown_side = _paper_table(side_by_side)
    shown_freelunch = _paper_table(freelunch)
    out = paths.REPORTS / "paper_replication.md"
    out.write_text(
        "# Paper-protocol replication\n\n"
        f"Source: **{dataset.source}** data. {config.split.n_folds}-fold CV x "
        f"{args.repeats} shuffled repeat(s): school folds are group-disjoint and student "
        "folds are stratified. Every model uses the paper's 16 stated inputs. Logistic "
        "regression gets the paper's `-1` missing-value sentinel; XGBoost and LightGBM "
        "take missing values natively; MaskMLP and MLP (Zeros) share one 64-64 network "
        "that encodes missing as `-1` (MaskMLP, with masked pre-training) or `0` (MLP "
        '(Zeros), no pre-training). The paper calls precision-recall area "AUC"; this '
        "report calls it PR-AUC (average precision) so it is not confused with ROC-AUC.\n\n"
        "The published comparators are the all-student rows of Table 1 in "
        "[Shangguan et al. (2024)](https://proceedings.neurips.cc/paper_files/"
        "paper/2024/file/862170d83a17b7c2ef3c5a58e7f1992d-Paper-Datasets_and_"
        "Benchmarks_Track.pdf).\n\n"
        "## Published versus replicated\n\n"
        + to_markdown(shown_side)
        + "\n\n`gap` is replication minus the published point estimate. The paper reports one "
        "five-fold aggregate, not its fold assignments, random seed, or uncertainty; therefore "
        "no single point gap can be uniquely explained. The repeated-CV SD quantifies only the "
        "variability of this implementation's legal fold assignments. It is deliberately not "
        "presented as a confidence interval around the published result.\n\n"
        "The remaining implementation differences are documented rather than hidden: this project "
        "uses the released analysis table's labelled students (see F6), train-only scaling, and "
        "pre-trains MaskMLP on each training fold only, where the paper pre-trained on every "
        "sample. The paper does not give its fold allocation, hyper-parameters beyond MaskMLP's "
        "64-unit three-layer network and 25% mask, or the boosters' settings. Those unresolved "
        "details, plus the labelled-population discrepancy, are the documented explanation for "
        "every numerical gap.\n\n"
        "## School free-lunch re-test\n\n"
        "FreeLunch is added only to the same 16 paper inputs of the logistic model. Each row is "
        "paired on identical folds; the PR-AUC interval is a 95% student bootstrap interval.\n\n"
        + to_markdown(shown_freelunch)
        + "\n\nThe default feature contract remains unchanged: FreeLunch is a school-level "
        "context feature, not a default student ranking input.\n\n"
        "## Data preparation\n\n"
        + "\n".join(f"- {row}" for row in prepared_rows)
        + "\n\nMachine-readable tables: "
        + f"`{paths.rel(side_path)}` and `{paths.rel(freelunch_path)}`.\n"
    )
    print("published versus replicated:")
    print(shown_side.to_string(index=False))
    print("\npaired free-lunch re-test:")
    print(shown_freelunch.to_string(index=False))
    print(f"\nwrote {paths.rel(out)}, {paths.rel(side_path)}, and {paths.rel(freelunch_path)}")
    return 0


def _cmd_model_card(config: Config, args: argparse.Namespace) -> int:
    """Generate the model card from a sidecar and T34's fairness table."""
    from pathlib import Path

    from . import model_card, persist

    directory = Path(args.dir) if args.dir else persist.default_dir("logistic", config.target)
    metadata = persist.read_metadata(directory)
    fairness = model_card.load_fairness(args.fairness)
    text = model_card.render(metadata, fairness, bundle_dir=paths.rel(directory))
    out = args.out or paths.ROOT / "docs" / "model_card.md"
    out = paths.ROOT / out if not out.is_absolute() else out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {paths.rel(out)} from {paths.rel(directory / persist.META_FILE)}")
    return 0


def _cmd_model(config: Config, args: argparse.Namespace) -> int:
    """Train, inspect or verify a saved model bundle."""
    import json

    from . import persist

    if args.model_command == "train":
        frame, dataset = _prepared(config)
        data_info = {"source": dataset.source}
        if dataset.is_real and dataset.path is not None:
            data_info["file"] = dataset.path.name
            data_info["file_sha256"] = persist._sha256(dataset.path)
        else:
            data_info["generator"] = (
                f"ecri.datagen(seed={config.seed}, rows={config.synthetic_rows})"
            )
        print(f"training `{args.model}`: {config.split.n_folds} folds x {args.repeats} repeats ...")
        bundle = persist.train_bundle(
            frame,
            config.target,
            args.model,
            strategy=config.split.strategy,
            n_folds=config.split.n_folds,
            repeats=args.repeats,
            seed=config.seed,
            data_info=data_info,
        )
        directory = persist.save_bundle(bundle, args.out)
        rec = bundle.metadata["operating_points"]["recommended"]
        print(f"\n{bundle.summary()}")
        print(
            f"  operating point at 1:1: flags {rec['flagged_rate']:.1%}, catches "
            f"{rec['recall_at_risk']:.1%} of at-risk students — rank, don't flag (F11)"
        )
        if not dataset.is_real:
            print(
                "  WARNING: trained on SYNTHETIC data — fine for building the app, "
                "not for any claim about students. `make data` fetches the real files."
            )
        print(f"\nsaved {paths.rel(directory)}")
        return 0

    directory = args.dir or persist.default_dir("logistic", config.target)
    if args.model_command == "show":
        meta = persist.read_metadata(directory)
        if args.json:
            print(json.dumps(meta, indent=2))
            return 0
        cv, data, code = meta["cv"], meta["data"], meta["code"]
        print(f"{meta['model']['name']} → {meta['target']}  (format {meta['format_version']})")
        print(
            f"  data      {data['source']}, {data['rows']:,} rows, "
            f"{data['positive_rate']:.1%} adequate growth"
        )
        print(f"  CV AUC    {cv['auc_mean']:.3f} ± {cv['auc_sd']:.3f}")
        print(
            f"  code      ecri {code['ecri']} @ {str(code['git_sha'])[:12]}"
            + (" (dirty)" if code.get("git_dirty") else "")
        )
        print(f"  features  {len(meta['features'])}: {', '.join(meta['features'])}")
        print(f"  created   {meta['created_utc']}")
        return 0

    if args.model_command == "verify":
        bundle = persist.load_bundle(directory)
        print(
            "integrity OK: sha256 matches, features agree, probe reproduces "
            f"({paths.rel(directory)})"
        )
        if not args.cv:
            return 0
        frame, _ = _prepared(config)
        recorded = bundle.metadata["cv"]["auc_mean"]
        reproduced = persist.reproduce_cv(bundle, frame)
        agree = round(recorded, 3) == round(reproduced, 3)
        print(
            f"CV AUC recorded {recorded:.6f}, reproduced {reproduced:.6f} — "
            + ("agree to 3 dp" if agree else "DISAGREE")
        )
        return 0 if agree else 1
    raise SystemExit(f"unknown model command {args.model_command!r}")


def _cmd_rank(config: Config, args: argparse.Namespace) -> int:
    """Rank students from a CSV, most at risk first."""
    from . import inference, persist

    bundle = persist.load_bundle(args.model_dir or persist.default_dir("logistic", config.target))
    records = pd.read_csv(args.input)
    ranking = inference.rank(
        records,
        bundle,
        budget=args.budget,
        id_column=args.id_column,
        ignore_unknown=args.ignore_unknown,
    )
    print(ranking.summary())
    for note in ranking.warnings:
        print(f"  note: {note}")
    shown = ranking.table.head(args.show)
    cols = [
        "rank",
        ranking.id_column,
        "p_adequate_growth",
        "risk_percentile",
        "features_present",
        "notes",
    ]
    print(f"\n{shown[cols].round(3).to_string(index=False)}")
    print("\nA ranking is a prompt to look more closely, not a placement decision.")
    if args.out:
        ranking.table.to_csv(args.out, index=False)
        print(f"wrote {args.out}")
    return 0


def _cmd_reproduce(config: Config, args: argparse.Namespace) -> int:
    """Re-derive the headline numbers and compare them with the committed record."""
    from . import reproduce

    print(
        f"reproducing the canonical results (always {reproduce.CANONICAL['repeats']} repeats; "
        "--target and --strategy do not apply)"
    )
    record = reproduce.run(progress=lambda message: print(f"  {message}"))

    if args.write:
        previous = None
        if reproduce.EXPECTED_PATH.is_file():
            previous = reproduce.load_expected()
        path = reproduce.write_expected(record)
        readme = reproduce.README_PATH.read_text()
        reproduce.README_PATH.write_text(reproduce.render_readme(readme, record))
        print(f"recorded {paths.rel(path)} and regenerated the README results table")
        if previous is not None and previous.get("config") == record["config"]:
            checks, _ = reproduce.compare(record, previous)
            moved = [c for c in checks if not c.ok]
            print(f"{len(moved)} number(s) moved beyond {reproduce.TOLERANCE:g} vs the old record")
            for check in moved:
                print(check.line())
        return 0

    expected = reproduce.load_expected()
    strict = reproduce.same_platform(record, expected)
    checks, unrecorded = reproduce.compare(record, expected, strict=strict)
    failed = [c for c in checks if not c.ok]
    gated = [c for c in checks if c.gated]
    env_then, env_now = expected.get("environment", {}), record["environment"]
    differs = {k: (env_then.get(k), v) for k, v in env_now.items() if env_then.get(k) != v}
    if differs:
        print(
            "environment differs from the recording run: "
            + ", ".join(f"{k} {a} → {b}" for k, (a, b) in differs.items())
        )
    if not strict:
        print(
            "different platform (OS or CPU) from the recording run: thresholded counts "
            f"({', '.join(sorted(reproduce.THRESHOLDED))}) and every number from "
            f"{', '.join(sorted(reproduce.PLATFORM_DEPENDENT_MODELS))} are reported, not "
            "gated; every other number, verdict and list is gated as usual"
        )
        for check in checks:
            if not check.gated and not check.within:
                print(check.line())
    if failed:
        print(
            f"\nFAILED: {len(failed)} of {len(gated)} gated numbers moved by more than "
            f"{reproduce.TOLERANCE:g}:"
        )
        for check in failed:
            print(check.line())
    else:
        worst = max(
            (
                abs(float(c.actual) - float(c.expected))
                for c in gated
                if isinstance(c.expected, float) and isinstance(c.actual, float)
            ),
            default=0.0,
        )
        reported = f"; {len(checks) - len(gated)} reported" if not strict else ""
        print(
            f"\nreproduced: all {len(gated)} gated numbers agree to 3 dp "
            f"(largest difference {worst:.1e}{reported})"
        )
    if unrecorded:
        print(f"note: {len(unrecorded)} number(s) not in the record: {unrecorded[:5]}")
    return 1 if failed else 0


def _cmd_readme(config: Config, args: argparse.Namespace) -> int:
    """Regenerate (or check) the README results table from the committed record."""
    from . import reproduce

    record = reproduce.load_expected()
    current = reproduce.README_PATH.read_text()
    rendered = reproduce.render_readme(current, record)
    if args.check:
        if rendered != current:
            print(
                "README results table is out of date with results/expected.json — "
                "run `ecri readme`",
                file=sys.stderr,
            )
            return 1
        print("README results table matches results/expected.json")
        return 0
    reproduce.README_PATH.write_text(rendered)
    print("README results table regenerated from results/expected.json")
    return 0


def _cmd_report(config: Config, args: argparse.Namespace) -> int:
    """Generate (or check) the final report from the committed result record."""
    from . import final_report, reproduce

    record = reproduce.load_expected()
    rendered = final_report.render(record)
    path = final_report.FINAL_REPORT_PATH
    if args.check:
        if not path.is_file() or path.read_text() != rendered:
            print(
                "final report is out of date with results/expected.json — run `ecri report`",
                file=sys.stderr,
            )
            return 1
        print("final report matches results/expected.json")
        return 0
    final_report.write(record, path)
    print(f"wrote {paths.rel(path)} from results/expected.json")
    return 0


def _user_facing(command):
    """Report input and integrity problems as one line on stderr, exit 2.

    These are mistakes a user can fix (a labelled file, a missing bundle), so
    a traceback would be noise. Anything else still raises.
    """

    def run(config: Config, args: argparse.Namespace) -> int:
        from . import inference, persist, reproduce

        try:
            return command(config, args)
        except (
            inference.InputError,
            split.LeakageError,
            persist.IntegrityError,
            reproduce.ReproductionError,
            FileNotFoundError,
        ) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    run.__doc__ = command.__doc__
    return run


cmd_model = _user_facing(_cmd_model)
cmd_model_card = _user_facing(_cmd_model_card)
cmd_rank = _user_facing(_cmd_rank)
cmd_reproduce = _user_facing(_cmd_reproduce)
cmd_readme = _user_facing(_cmd_readme)
cmd_report = _user_facing(_cmd_report)


COMMANDS = {
    "synth": cmd_synth,
    "check": cmd_check,
    "eda": cmd_eda,
    "baseline": cmd_baseline,
    "cv": cmd_cv,
    "impute": cmd_impute,
    "importance": cmd_importance,
    "explain": cmd_explain,
    "fairness": cmd_fairness,
    "calibrate": cmd_calibrate,
    "school": cmd_school,
    "paper-replication": cmd_paper_replication,
    "raw-features": cmd_raw_features,
    "maskmlp": cmd_maskmlp,
    "gain-regression": cmd_gain_regression,
    "model": cmd_model,
    "model-card": cmd_model_card,
    "rank": cmd_rank,
    "reproduce": cmd_reproduce,
    "readme": cmd_readme,
    "report": cmd_report,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ecri", description=__doc__)
    parser.add_argument("--config", help="path to a YAML config (default: configs/default.yaml)")
    parser.add_argument("--target", choices=schema.TARGETS, help="override the configured target")
    parser.add_argument("--strategy", choices=["school", "student"], help="override split strategy")
    parser.add_argument("-q", "--quiet", action="store_true", help="suppress warnings")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="validate the data against the contract")
    sub.add_parser("eda", help="write reports/eda.md and figures")
    p_synth = sub.add_parser("synth", help="write a synthetic analysis table")
    p_synth.add_argument("--rows", type=int, default=0)
    p_synth.add_argument(
        "--features-only",
        action="store_true",
        help="write an `ecri rank` input (id + model inputs, no outcomes) instead",
    )
    p_base = sub.add_parser("baseline", help="fit and score the baselines")
    p_base.add_argument("--repeats", type=int, default=1, help="repeat over N random splits")

    p_cv = sub.add_parser("cv", help="cross-validate and compare models")
    p_cv.add_argument("--models", help="comma-separated names (default: every available model)")
    p_cv.add_argument("--repeats", type=int, default=5, help="independent fold plans")
    p_cv.add_argument("--reference", default="logistic", help="model to compare the rest against")
    p_cv.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples")

    p_imp = sub.add_parser("impute", help="compare imputation strategies")
    p_imp.add_argument("--base", default="logistic", help="estimator to hold fixed")
    p_imp.add_argument("--repeats", type=int, default=5)
    p_imp.add_argument("--bootstrap", type=int, default=2000)

    p_fi = sub.add_parser("importance", help="permutation importance on held-out folds")
    p_fi.add_argument("--models", default="logistic", help="comma-separated names")
    p_fi.add_argument("--repeats", type=int, default=3)
    p_fi.add_argument("--top", type=int, default=12, help="rows to print")

    p_exp = sub.add_parser("explain", help="write SHAP explanations; requires the explain extra")
    p_exp.add_argument("--repeats", type=int, default=3, help="repeats for permutation comparison")
    p_exp.add_argument("--top", type=int, default=14, help="features in the summary plot")

    p_fair = sub.add_parser("fairness", help="evaluate fairness slices with bootstrap intervals")
    p_fair.add_argument("--repeats", type=int, default=10)
    p_fair.add_argument("--bootstrap", type=int, default=2000)

    p_cal = sub.add_parser("calibrate", help="reliability curves and threshold selection")
    p_cal.add_argument("--model", default="logistic")
    p_cal.add_argument("--repeats", type=int, default=5)
    p_cal.add_argument(
        "--cost-ratio",
        type=float,
        default=calibrate.DEFAULT_COST_RATIO,
        help="cost of missing an at-risk child vs a false flag",
    )

    p_sch = sub.add_parser("school", help="does school-level context help?")
    p_sch.add_argument("--base", default="logistic")
    p_sch.add_argument("--repeats", type=int, default=5)
    p_sch.add_argument("--bootstrap", type=int, default=2000)

    p_paper = sub.add_parser(
        "paper-replication", help="replicate the published logistic protocol and re-test free lunch"
    )
    p_paper.add_argument("--repeats", type=int, default=10)
    p_paper.add_argument("--bootstrap", type=int, default=2000)
    p_paper.add_argument(
        "--all-targets", action="store_true", help="run both Word Identification and Word Attack"
    )

    sub.add_parser("raw-features", help="when the raw file's SAwsS and SArcS were measured (T31)")

    p_mask = sub.add_parser("maskmlp", help="compare MaskMLP variants with logistic and MLP")
    p_mask.add_argument("--repeats", type=int, default=10)
    p_mask.add_argument("--bootstrap", type=int, default=2000)

    p_gain = sub.add_parser("gain-regression", help="evaluate regression on raw t0-to-t1 gain")
    p_gain.add_argument("--repeats", type=int, default=10)
    p_gain.add_argument("--bootstrap", type=int, default=2000)

    p_model = sub.add_parser("model", help="train, inspect and verify a saved model")
    msub = p_model.add_subparsers(dest="model_command", required=True)
    p_train = msub.add_parser("train", help="evaluate, calibrate, fit and save a bundle")
    p_train.add_argument("--model", default="logistic", help="registry name (default logistic)")
    p_train.add_argument("--repeats", type=int, default=5)
    p_train.add_argument("--out", help="bundle directory (default models/<model>-<target>)")
    p_show = msub.add_parser("show", help="print a bundle's metadata without loading it")
    p_show.add_argument("dir", nargs="?", help="bundle directory")
    p_show.add_argument("--json", action="store_true", help="print the raw sidecar")
    p_ver = msub.add_parser("verify", help="check a bundle's integrity")
    p_ver.add_argument("dir", nargs="?", help="bundle directory")
    p_ver.add_argument("--cv", action="store_true", help="also reproduce the recorded CV AUC")

    p_card = sub.add_parser("model-card", help="generate docs/model_card.md from model metadata")
    p_card.add_argument("dir", nargs="?", help="bundle directory")
    p_card.add_argument(
        "--fairness",
        type=paths.ROOT.joinpath,
        default=paths.REPORTS / "fairness_slices.csv",
        help="T34 fairness CSV (default: reports/fairness_slices.csv)",
    )
    p_card.add_argument(
        "--out",
        type=paths.ROOT.joinpath,
        default=paths.ROOT / "docs" / "model_card.md",
        help="model-card destination (default: docs/model_card.md)",
    )

    p_rank = sub.add_parser("rank", help="rank students from a CSV, most at risk first")
    p_rank.add_argument("input", help="CSV of students: an id column plus model inputs")
    p_rank.add_argument("--model-dir", help="bundle directory (default models/logistic-<target>)")
    p_rank.add_argument("--budget", type=int, help="return only the top N students")
    p_rank.add_argument("--id-column", default=schema.STUDENT_ID)
    p_rank.add_argument(
        "--ignore-unknown",
        action="store_true",
        help="drop columns the model does not use instead of refusing",
    )
    p_rank.add_argument("--out", help="write the full ranking to this CSV")
    p_rank.add_argument("--show", type=int, default=15, help="rows to print")

    p_rep = sub.add_parser("reproduce", help="re-derive headline numbers, compare to the record")
    p_rep.add_argument(
        "--write",
        action="store_true",
        help="re-record results/expected.json and regenerate the README table",
    )
    p_md = sub.add_parser("readme", help="regenerate the README results table from the record")
    p_md.add_argument("--check", action="store_true", help="exit 1 if the README is out of date")
    p_report = sub.add_parser("report", help="generate the final report from the result record")
    p_report.add_argument(
        "--check", action="store_true", help="exit 1 if the final report is out of date"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    overrides = {}
    if args.target:
        overrides["target"] = args.target
    if args.strategy:
        from dataclasses import replace

        overrides["split"] = replace(config.split, strategy=args.strategy)
    if overrides:
        from dataclasses import replace

        config = replace(config, **overrides)

    # catch_warnings scopes --quiet to this call. A bare simplefilter() would
    # mutate the process-wide filter and silence an importing caller's warnings
    # too, which is how the synthetic-data warning went missing under pytest.
    with contextlib.ExitStack() as stack:
        if args.quiet:
            stack.enter_context(warnings.catch_warnings())
            warnings.simplefilter("ignore")
        return COMMANDS[args.command](config, args)


if __name__ == "__main__":
    sys.exit(main())
