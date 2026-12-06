"""Generate the final project report from the committed reproduction record.

The report deliberately reads no analysis artefacts besides
``results/expected.json``. That record is checked by ``ecri reproduce``;
keeping this renderer narrow prevents prose from introducing an untraceable
number. The only other inputs are constants: the paper's published Table 1.
"""

from __future__ import annotations

from typing import Any

from . import paper_replication, reproduce
from .shap_explain import describe_shift

FINAL_REPORT_PATH = reproduce.paths.ROOT / "docs" / "final_report.md"

SLICE_LABELS = {
    "LEP": "Limited English proficiency",
    "SpEd": "Special education",
    "Gender": "Gender",
    "Tx": "ECRI intervention",
    "FreeLunchTercile": "School free-lunch tercile",
}


def _display(name: str) -> str:
    return reproduce.DISPLAY.get(name, name.replace("_", " ").title())


def _signed(value: float) -> str:
    return f"{value:+.3f}".replace("-", "−")


def _interval(paired: dict[str, Any]) -> str:
    return f"{_signed(paired['delta'])} [{_signed(paired['ci_low'])}, {_signed(paired['ci_high'])}]"


def _verdict(comparison: dict[str, Any]) -> str:
    if not comparison["decisive"]:
        return "within noise"
    return "worse" if comparison["delta"] < 0 else "better"


def _gap(low: float, high: float) -> str:
    return "clears noise" if low > 0 or high < 0 else "within noise"


def _names(names: list[str]) -> str:
    """'A, B and C'; with semicolons when a display name has its own comma."""
    shown = [_display(n) for n in names]
    if len(shown) <= 1:
        return "".join(shown)
    if any("," in name for name in shown):
        return "; ".join(shown[:-1]) + "; and " + shown[-1]
    return ", ".join(shown[:-1]) + " and " + shown[-1]


def _model_table(record: dict[str, Any]) -> str:
    models = record["model_comparison"]["models"]
    versus = record["model_comparison"]["vs_reference"]
    reference = record["config"]["reference"]
    rows = [
        "| Model | ROC-AUC (mean ± SD) | Average precision | Brier | vs "
        f"{_display(reference).lower()}, 95% CI |",
        "|---|---:|---:|---:|---|",
    ]
    for name in sorted(models, key=lambda n: -models[n]["auc_mean"]):
        result = models[name]
        auc = f"{result['auc_mean']:.3f} ± {result['auc_sd']:.3f}"
        if name == reference:
            rows.append(
                f"| **{_display(name)}** | **{auc}** | {result['ap_mean']:.3f} | "
                f"{result['brier_mean']:.3f} | — |"
            )
            continue
        paired = versus[name]
        rows.append(
            f"| {_display(name)} | {auc} | {result['ap_mean']:.3f} | "
            f"{result['brier_mean']:.3f} | {_interval(paired)} · {_verdict(paired)} |"
        )
    return "\n".join(rows)


def _decision(record: dict[str, Any]) -> str:
    reference = record["config"]["reference"]
    models = record["model_comparison"]["models"]
    versus = record["model_comparison"]["vs_reference"]
    result = models[reference]
    ranked = sorted(versus, key=lambda n: -models[n]["auc_mean"])
    better = [n for n in ranked if versus[n]["decisive"] and versus[n]["delta"] > 0]
    tied = [n for n in ranked if not versus[n]["decisive"]]
    worse = [n for n in ranked if versus[n]["decisive"] and versus[n]["delta"] < 0]
    if better:
        opening = (
            f"**{_names(better)} beat {_display(reference).lower()} decisively.** "
            f"{_display(reference)}'s"
        )
        closing = (
            "A decisive gain changes the model behind the product, not the product: a "
            "ranked review queue under a stated support budget."
        )
    else:
        opening = f"**{_display(reference)} is the model to ship.** Its"
        closing = (
            "With no flexible model ahead, the simplest one stays: the useful product is "
            "a ranked review queue under a stated support budget, rather than an "
            "automatic yes/no flag."
        )
    return (
        f"{opening} recorded ROC-AUC is **{result['auc_mean']:.3f} ± "
        f"{result['auc_sd']:.3f}**. Within noise of it: {_names(tied) or 'none'}. "
        f"Decisively worse: {_names(worse) or 'none'}. {closing}"
    )


# Mean pairwise cosine at or above this means pre-training mapped students
# onto (nearly) one embedding direction.
COLLAPSED = 0.9
BOOSTERS = ("xgboost", "lightgbm")


def _boosting_verdict(record: dict[str, Any]) -> str:
    versus = record["model_comparison"]["vs_reference"]
    reference = _display(record["config"]["reference"]).lower()
    ahead = [n for n in BOOSTERS if versus[n]["decisive"] and versus[n]["delta"] > 0]
    if ahead:
        return f"{_names(ahead)} clears noise above {reference}."
    return f"Two more flexible models, no gain over {reference}."


def _maskmlp(record: dict[str, Any]) -> str:
    models = record["model_comparison"]["models"]
    versus = record["model_comparison"]["vs_reference"]
    section = record["maskmlp"]
    variants = ("masked_mlp", "masked_mlp_blocks", "masked_mlp_nopretrain")
    rows = ["| Variant | ROC-AUC | vs logistic, 95% CI | vs no pre-training, 95% CI |"]
    rows.append("|---|---:|---|---|")
    for name in variants:
        effect = section["pretraining_effect"].get(name)
        rows.append(
            f"| {_display(name)} | {models[name]['auc_mean']:.3f} ± "
            f"{models[name]['auc_sd']:.3f} | {_interval(versus[name])} · "
            f"{_verdict(versus[name])} | "
            + (f"{_interval(effect)} · {_verdict(effect)}" if effect else "—")
            + " |"
        )
    collapse = section["collapse"]
    blocks = "; ".join(
        "{" + ", ".join(f"`{c}`" for c in block) + "}" for block in section["blocks"]
    )
    losses = " and ".join(
        f"{d['pretrain_loss_first']:.3f} to {d['pretrain_loss_last']:.4f} ({_display(n)})"
        for n, d in collapse.items()
    )
    cosines = " and ".join(f"{d['pair_cosine']:.3f}" for d in collapse.values())
    if all(d["pair_cosine"] >= COLLAPSED for d in collapse.values()):
        reading = (
            "Pre-training collapses. The objective has no negative pairs, so mapping every "
            "student to one embedding direction minimises it: fitted once on every "
            f"labelled student, the cosine loss fell from {losses}, and the mean cosine "
            f"between different students' embeddings reached {cosines}. Fine-tuning then "
            "has to undo that."
        )
    else:
        reading = (
            "Fitted once on every labelled student, the cosine loss fell from "
            f"{losses}; the mean cosine between different students' embeddings was "
            f"{cosines}, short of a collapse onto one direction."
        )
    return (
        "\n".join(rows)
        + f"\n\n{reading} The block variant learned its blocks from the training rows' "
        f"co-missingness: {blocks}."
    )


def _gain(record: dict[str, Any]) -> str:
    g = record["gain_regression"]
    c, r, paired = g["classifier"], g["regressor"], g["regressor_vs_classifier"]
    return (
        "| Model | ROC-AUC | Average precision | Accuracy at the cut |\n|---|---:|---:|---:|\n"
        f"| Direct classification (logistic) | {c['auc_mean']:.3f} ± {c['auc_sd']:.3f} | "
        f"{c['ap_mean']:.3f} | {c['accuracy_at_cut']:.3f} |\n"
        f"| Ridge on the raw gain | {r['auc_mean']:.3f} ± {r['auc_sd']:.3f} | "
        f"{r['ap_mean']:.3f} | {r['accuracy_at_cut']:.3f} |\n\n"
        f"Ridge − logistic: **{_interval(paired)}**, {_verdict(paired)}. The regressor's "
        f"out-of-fold fit is RMSE {r['rmse_mean']:.2f} ± {r['rmse_sd']:.2f}, MAE "
        f"{r['mae_mean']:.2f} ± {r['mae_sd']:.2f} and R² {r['r2_mean']:.3f} ± "
        f"{r['r2_sd']:.3f}. "
        + (
            f"Ranking by the predicted gain (label = gain ≥ {g['threshold']:g}) "
            + {
                "within noise": "recovers no more than the classifier does.",
                "better": "ranks decisively better than the classifier.",
                "worse": "ranks decisively worse than the classifier.",
            }[_verdict(paired)]
        )
    )


def _raw(record: dict[str, Any]) -> str:
    raw = record["raw_features"]
    columns = list(raw)
    times = list(raw[columns[0]])
    rows = ["| Time point | " + " | ".join(f"`{c}`" for c in columns) + " |"]
    rows.append("|---|" + "---:|" * len(columns))
    for t in times:
        label = t.replace("t", "t=", 1).replace("_", ".")
        rows.append(f"| {label} | " + " | ".join(f"{raw[c][t]:,}" for c in columns) + " |")
    return "\n".join(rows)


def _raw_verdict(record: dict[str, Any]) -> str:
    raw = record["raw_features"]
    baseline = {
        c: sum(n for t, n in counts.items() if t in ("t0", "t0_5")) for c, counts in raw.items()
    }
    if not any(baseline.values()):
        return (
            "Both appear only at outcome time, so they can never be model inputs; there "
            "is nothing to add."
        )
    present = ", ".join(f"`{c}` ({n:,})" for c, n in baseline.items() if n)
    return f"Baseline values exist for {present}; these could be joined as t=0 inputs."


def _explanations(record: dict[str, Any]) -> str:
    e = record["explanations"]
    shifts = "\n".join(f"- {describe_shift(s)}" for s in e["shifts"])
    noisy = ", ".join(f"`{f}`" for f in e["noisy"]) or "none"
    return (
        f"SHAP and held-out permutation importance agree with Spearman **ρ = "
        f"{e['spearman_rho']:.3f}**. Top five under SHAP: "
        + ", ".join(f"`{f}`" for f in e["shap_top"])
        + "; under permutation: "
        + ", ".join(f"`{f}`" for f in e["permutation_top"])
        + f". The largest rank shifts:\n\n{shifts}\n\nPermutation drops within noise of "
        f"zero: {noisy}. A shift onto one of these is not evidence either way."
    )


def _fairness(record: dict[str, Any]) -> str:
    rows = [
        "| Slice | Group | n | ROC-AUC | AUC gap vs rest, 95% CI | At-risk recall | "
        "Recall gap vs rest, 95% CI |",
        "|---|---|---:|---:|---|---:|---|",
    ]
    flagged = []
    for slice_name, groups in record["fairness"].items():
        for group, m in groups.items():
            auc_gap = _gap(m["auc_gap_low"], m["auc_gap_high"])
            recall_gap = _gap(m["recall_gap_low"], m["recall_gap_high"])
            rows.append(
                f"| {SLICE_LABELS.get(slice_name, slice_name)} | {group} | {m['n']} | "
                f"{m['auc']:.3f} | {_signed(m['auc_gap_vs_rest'])} "
                f"[{_signed(m['auc_gap_low'])}, {_signed(m['auc_gap_high'])}] · {auc_gap} | "
                f"{m['recall_at_risk']:.3f} | {_signed(m['recall_gap_vs_rest'])} "
                f"[{_signed(m['recall_gap_low'])}, {_signed(m['recall_gap_high'])}] · "
                f"{recall_gap} |"
            )
            if auc_gap == "clears noise":
                flagged.append(f"{slice_name}={group} (AUC)")
            if recall_gap == "clears noise":
                flagged.append(f"{slice_name}={group} (at-risk recall)")
    summary = (
        "Gaps that clear their bootstrap interval: " + ", ".join(flagged) + "."
        if flagged
        else "No slice gap clears its bootstrap interval."
    )
    return "\n".join(rows) + "\n\n" + summary


def _paper(record: dict[str, Any]) -> str:
    rows = [
        "| Task | Split | Model | Paper accuracy | Ours | Paper PR-AUC | Ours |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    frl = ["| Task | Split | PR-AUC with free lunch − without, 95% CI |", "|---|---|---|"]
    for target, splits in record["paper_replication"].items():
        task = paper_replication.TASKS[target]
        for strategy, cell in splits.items():
            for model, published in paper_replication.PUBLISHED.items():
                accuracy, pr_area = published[target][strategy]
                ours = cell[model]
                rows.append(
                    f"| {task} | {strategy} | {published['label']} | {accuracy:.4f} | "
                    f"{ours['accuracy_mean']:.4f} ± {ours['accuracy_sd']:.4f} | "
                    f"{pr_area:.4f} | {ours['average_precision']:.4f} ± "
                    f"{ours['average_precision_sd']:.4f} |"
                )
            frl.append(
                f"| {task} | {strategy} | {_interval(cell['freelunch'])} · "
                f"{_verdict(cell['freelunch'])} |"
            )
    return (
        "\n".join(rows)
        + "\n\nThe free-lunch re-test (F13) under the same protocol:\n\n"
        + "\n".join(frl)
    )


def render(record: dict[str, Any]) -> str:
    """Render the final Markdown report from one validated result record."""
    cfg = record["config"]
    rules = record["label_rule"]
    models = record["model_comparison"]["models"]
    versus = record["model_comparison"]["vs_reference"]
    reference = cfg["reference"]
    deployed = record["deployed_model"]
    data = record["data"]
    labels = "\n".join(
        f"- `{name}`: gain in `{name.removesuffix('_target')}` of at least "
        f"{rule['threshold']:g}; exact agreement for {rule['n']:,} / {rule['n']:,} "
        f"students ({100 * rule['accuracy']:.1f}%)."
        for name, rule in rules.items()
    )
    boosters = " and ".join(
        f"{_display(n)} {models[n]['auc_mean']:.3f} ± {models[n]['auc_sd']:.3f} "
        f"({_interval(versus[n])}, {_verdict(versus[n])})"
        for n in BOOSTERS
    )

    return f"""# Final report — ECRI reading performance

> Generated by `ecri report` from [`results/expected.json`](../results/expected.json).
> Do not edit measured values here: `make report` first runs the reproduction
> gate, then rewrites this document from the committed result record.

## Question and outcome

This project asks which early readers are most likely to make adequate growth,
using baseline information only. The primary outcome is `{cfg["target"]}`.
The two observed labels are exactly reconstructed as:

{labels}

That makes this a baseline responder-prediction task, not a score-level or
post-intervention prediction task. The leakage guard rejects post-baseline
measurements before fitting or ranking.

## Evaluation

We compared {len(models)} models with {cfg["n_folds"]}-fold
{cfg["strategy"]}-disjoint cross-validation, repeated {cfg["repeats"]} times
with seed `{cfg["seed"]}`. ROC-AUC is pooled from held-out predictions for each
repeat. Each comparison against {_display(reference).lower()} uses a paired
student bootstrap with held-out folds fixed ({cfg["bootstrap"]:,} resamples).

{_model_table(record)}

## Decision

{_decision(record)}

The deployable logistic sidecar was evaluated at
**{deployed["auc_mean"]:.3f} ± {deployed["auc_sd"]:.3f}** over
{cfg["bundle_repeats"]} repeated {cfg["strategy"]}-split runs. It is calibrated
for ranking, but no group-level metric is a confidence interval for an
individual reader.

## What the extensions found

Every result below uses the same data, seed and fold plan as the table above,
and is re-derived by the reproduction gate.

### Boosting (T29)

{boosters}. {_boosting_verdict(record)}

### The paper's MaskMLP (T32)

The paper's masked-input pre-training, its block-masking variant, and the same
network trained without pre-training (the ablation that isolates what
pre-training adds):

{_maskmlp(record)}

### Regression on the raw gain (T30)

The label throws away how far each student lands from the cut, so a ridge
regressor predicts the gain itself and students are ranked by the prediction:

{_gain(record)}

### Richer baseline features (T31)

The raw file's two assessments that the analysis table drops were never
measured at baseline. Students with a recorded value:

{_raw(record)}

{_raw_verdict(record)}

### Explanations (T33)

{_explanations(record)}

### Fairness slices (T34)

Out-of-fold scores of the reference model, each group against the rest of the
cohort ({cfg["bootstrap"]:,} bootstrap resamples):

{_fairness(record)}

At-risk recall is a thresholded count (at 0.5), so it moves in steps; the
model card states the cost ratio behind any threshold, and the ranked queue
does not use one.

### The paper's own protocol (T35)

The paper's 16 inputs, its missing-value handling, its two split settings and
its two metrics (accuracy and precision-recall area), for every model in its
Table 1 baseline set, over {cfg["repeats"]} repeats:

{_paper(record)}

The paper reports one five-fold aggregate with no fold assignment, seed or
interval, so no single gap can be uniquely explained; the SD shows only how
much this implementation moves between legal fold draws. The documented
differences are the released table's labelled population (F6), train-only
scaling, and pre-training on each training fold rather than on every sample.

## Scope and limits

The tool is for readers with a baseline Woodcock assessment, not as a
whole-school screener. It supports human review and resource allocation; it is
not a placement, diagnosis, eligibility, retention, or denial-of-support
decision. Missing-data notes, current assessments, and educator evidence must
remain in the review process. See the generated [model card](model_card.md) for
calibration, threshold assumptions, fairness slices, and additional limits.

## Reproduction and provenance

Every number above is read directly from the committed result record. That
record pins the source data to commit `{data["commit"]}` and stores SHA-256
hashes for its {len(data["sha256"])} input files. Run:

```bash
make data       # fetch and checksum the pinned data
make report     # reproduce the record, then regenerate this report
```

`make report` fails if a recorded result moves by more than
{reproduce.TOLERANCE:g}, if a paired-comparison verdict changes, or if the
data/configuration does not match. On another OS or CPU, thresholded counts and
XGBoost's numbers are reported rather than gated (F16 in
[findings.md](findings.md)). The exact environment, seed audit, and
cross-platform policy are documented in [reproducibility.md](reproducibility.md).
"""


def write(record: dict[str, Any], path=FINAL_REPORT_PATH) -> None:
    """Write the rendered report, creating its parent directory when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(record))
