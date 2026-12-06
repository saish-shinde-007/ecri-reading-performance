"""Render the model card from a saved sidecar and T34 slice results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .report import to_markdown


def load_fairness(path: str | Path) -> pd.DataFrame:
    """Read and minimally validate T34's machine-readable slice table."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is required for the model card; run `ecri fairness --repeats 10` first"
        )
    frame = pd.read_csv(path)
    required = {
        "slice",
        "group",
        "n",
        "auc",
        "auc_low",
        "auc_high",
        "recall_at_risk",
        "recall_gap_low",
        "recall_gap_high",
        "recall_gap_verdict",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"fairness table is missing required columns: {missing}")
    return frame


def _fmt(value: object, decimals: int = 3) -> str:
    return f"{float(value):.{decimals}f}"


def _group(value: object) -> str:
    """'1.0' -> '1', so a float-coded group reads like an integer-coded one."""
    try:
        number = float(str(value))
    except ValueError:
        return str(value)
    return str(int(number)) if number.is_integer() else str(value)


# How the slice columns read in prose.
SLICE_NAMES = {"Tx": "intervention arm (Tx)", "FreeLunchTercile": "school free-lunch tercile"}


def _slice_list(slices: list[str]) -> str:
    names = [SLICE_NAMES.get(name, name) for name in slices]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _slice_summary(fairness: pd.DataFrame) -> tuple[str, str]:
    """The verdict sentences above the slice table and the caveat below it.

    Built from the table's own verdict columns, so the prose cannot claim a gap
    the numbers do not show.
    """
    order = list(dict.fromkeys(fairness["slice"]))

    def clearing(column: str) -> list[str]:
        flagged = set(fairness.loc[fairness[column] == "gap clears noise", "slice"])
        return [name for name in order if name in flagged]

    sentences = []
    if "auc_gap_verdict" in fairness:
        auc = clearing("auc_gap_verdict")
        sentences.append(
            f"ROC-AUC gaps cleared noise for {_slice_list(auc)}."
            if auc
            else "No slice's ROC-AUC gap cleared noise."
        )
    recall = clearing("recall_gap_verdict")
    within = [name for name in order if name not in recall]
    if not recall:
        sentences.append("No slice's recall-at-risk gap cleared noise.")
    elif within:
        sentences.append(
            f"Recall-at-risk gaps cleared noise for {_slice_list(recall)}, and were "
            f"within noise for {_slice_list(within)}."
        )
    else:
        sentences.append(f"Recall-at-risk gaps cleared noise for {_slice_list(recall)}.")

    widest = fairness.loc[(fairness["auc_high"] - fairness["auc_low"]).idxmax()]
    caveat = (
        f"The widest interval belongs to {widest['slice']}={_group(widest['group'])} "
        f"(n={int(widest['n'])}), whose ROC-AUC could be anywhere from "
        f"{_fmt(widest['auc_low'])} to {_fmt(widest['auc_high'])}."
    )
    return " ".join(sentences), caveat


def _fairness_table(fairness: pd.DataFrame) -> pd.DataFrame:
    """A compact, legible subset of the complete T34 slice result."""
    table = fairness.loc[
        :,
        [
            "slice",
            "group",
            "n",
            "auc",
            "auc_low",
            "auc_high",
            "recall_at_risk",
            "recall_gap_low",
            "recall_gap_high",
            "recall_gap_verdict",
        ],
    ].copy()
    table["group"] = table["group"].map(_group)
    table["auc (95% interval)"] = table.apply(
        lambda row: f"{_fmt(row['auc'])} [{_fmt(row['auc_low'])}, {_fmt(row['auc_high'])}]",
        axis=1,
    )
    table["recall at risk"] = table["recall_at_risk"].map(_fmt)
    table["recall gap vs rest (95% interval)"] = table.apply(
        lambda row: f"[{_fmt(row['recall_gap_low'])}, {_fmt(row['recall_gap_high'])}]",
        axis=1,
    )
    return table.loc[
        :,
        [
            "slice",
            "group",
            "n",
            "auc (95% interval)",
            "recall at risk",
            "recall gap vs rest (95% interval)",
            "recall_gap_verdict",
        ],
    ]


def render(metadata: dict[str, Any], fairness: pd.DataFrame, *, bundle_dir: str | Path) -> str:
    """Return a Markdown model card whose measured values come from inputs."""
    model = metadata["model"]
    data = metadata["data"]
    cv = metadata["cv"]
    evaluation = metadata["evaluation"]
    population = metadata["population"]
    calibration = metadata["calibration"]
    operating = metadata["operating_points"]
    recommended = operating["recommended"]
    tiers = ", ".join(_group(t) for t in population["training_tiers"]) or "none"
    fairness_markdown = to_markdown(_fairness_table(fairness))
    slice_verdicts, slice_caveat = _slice_summary(fairness)
    sweep = pd.DataFrame(operating["sweep"])
    sweep["cost_ratio"] = sweep["cost_ratio"].map(lambda value: f"{float(value):g}:1")
    for column in ("threshold", "flagged_rate", "recall_at_risk", "precision_at_risk"):
        if column in sweep:
            sweep[column] = sweep[column].map(_fmt)
    return f"""# Model card — {model["name"]}

**Status: research decision-support tool, not a placement system.** This card
was generated by `ecri model-card` from `{Path(bundle_dir) / "model.json"}` and
T34's `reports/fairness_slices.csv`; measured values below are not hand typed.

## Intended use

Use this model to **rank** in-scope readers for a teacher or support team to
look at more closely when resources are limited. It estimates the probability
of adequate Woodcock Word Identification growth, not a child's ability, need,
or placement. A roughly {_fmt(cv["auc_mean"])}-ROC-AUC ranker is a prompt for a
human review—**never** an eligibility, placement, retention, diagnosis, or
instructional decision by itself.

It is not validated for individual high-stakes decisions, whole-school
screening, or populations outside the scope below. Its prediction is one input
alongside teacher judgement, current assessment, family context, and local
policy.

## Model and population

- Model: `{model["description"]}` (`{model["name"]}`);
  `{len(metadata["features"])}` baseline features.
- Training data: **{data["rows"]:,} labelled students** from **{data["schools"]} schools**
  (`{data["source"]}` source; target `{metadata["target"]}`).
- In-population tier(s): **{tiers}**. The model was fit chiefly to Tier-2
  readers; it is not a whole-school screener (F3/F15).
- Key input: `{population["key_feature"]}`. It is missing for
  {_fmt(100 * population["key_feature_missing_rate"], 1)}% of the training
  population; outside the Woodcock-assessed Tier-2 subset it is not available
  for the cohort, so a score should not be treated as grounded there (F15).
- Missing values: deployment uses median imputation with missingness indicators
  **off** (`{model["preprocessor_note"]}`). This deliberately avoids treating a
  blank on an operational spreadsheet as evidence about a child (F14).

## Performance and uncertainty

Evaluation used **{evaluation["strategy"]}-split**, {evaluation["n_folds"]} folds
× {evaluation["repeats"]} repeat(s), seed `{evaluation["seed"]}`. The held-out
ROC-AUC was **{_fmt(cv["auc_mean"])} ± {_fmt(cv["auc_sd"])}** across repeats;
average precision was {_fmt(cv["ap_mean"])}; at-risk recall at the default
0.5 probability cut was {_fmt(cv["recall_at_risk_mean"])}; and Brier score was
{_fmt(cv["brier_mean"])}. These are group-level estimates, not guarantees for
an individual student or school.

Calibration uses {calibration["method"]} fit on {calibration["fit_on"]}. Its
calibrated Brier score ({_fmt(calibration["brier_calibrated"])}) is **in-sample**
and therefore optimistic; treat probabilities as ranking aids, not precise
individual forecasts.

## Thresholds and support capacity

The recommended operating point assumes a **{operating["recommended_cost_ratio"]:g}:1**
cost ratio: missing an at-risk reader costs that many times a false flag. At
that assumption, a calibrated probability below {_fmt(recommended["threshold"])}
would flag {_fmt(100 * recommended["flagged_rate"], 1)}% of the evaluation
population and catch {_fmt(100 * recommended["recall_at_risk"], 1)}% of at-risk
readers. The product should use a support budget and rank order, not this as a
bare yes/no rule.

{to_markdown(sweep)}

As the cost of a missed reader rises, the flag rate quickly approaches the
whole cohort (F11). A threshold without its stated cost ratio is not meaningful.

## Slice results and equity limits

T34 measured the following slices using 95% student-bootstrap intervals.
{slice_verdicts}
A gap that clears noise is a deployment risk to monitor, not a reason to
withhold support from any group.

{fairness_markdown}

{slice_caveat}
FreeLunch and racial composition are not default ranking inputs (F13/F21).

## Safety, privacy, and accountability

- Never merge post-baseline assessments or labels: they leak the outcome.
- Do not use a rank as a placement, diagnosis, discipline, grading, or resource
  denial decision. Review the student's current evidence with an educator.
- Preserve the `notes` and `missing_fields` returned by `ecri rank`; they mark
  scores outside the intended scope or with incomplete inputs.
- Monitor slice outcomes and local impacts before and during use. Stop using
  the ranking if it creates a material disparity or conflicts with educator
  evidence.
- The data is CC BY-NC-SA 4.0 and must not be committed. The bundle's
  provenance is recorded in `model.json`: ECRI `{metadata["code"]["ecri"]}` at
  `{metadata["code"]["git_sha"]}`, created `{metadata["created_utc"]}`.

## Reproduction

Run `make model-card` after downloading the data. It trains a fresh bundle,
runs T34's fairness analysis, and regenerates this card. Verify a bundle with
`ecri model verify --cv` before relying on its card.
"""
