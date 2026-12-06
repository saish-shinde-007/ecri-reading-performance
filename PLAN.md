# Plan

39 tickets. **100% shipped and released as `v1.0.0`**: phase 1, phase 2a, and
every phase-2b ticket.
The final 40% was split 30% Sarvesh / 10% us, weighted by effort rather than
ticket count.

| Slice | Tickets | Share | Status |
|---|---|---|---|
| Phase 1 — foundation | T01–T18 | 40% | ✅ shipped |
| Phase 2a — evaluation and models | T19–T26 | 20% | ✅ shipped (PR) |
| Phase 2b — **Sarvesh** | T29–T38 (issues #2–#11) | 30% | ✅ shipped |
| Phase 2b — **us** | T27, T28, T39 | 10% | ✅ shipped (tags `v0.9.0`, `v1.0.0`) |

Each ticket is one commit (or one small PR) with a definition of done, so
"finished" is a check rather than an opinion.

---

## Shipped

### Phase 1 — foundation (40%)

| # | Ticket |
|---|---|
| T01 | Scaffold: packaging, licence, make targets, data layout |
| T02 | Docs: proposal, file inventory, data licence |
| T03 | Paths and typed config |
| T04 | Data contract for the 30 published columns |
| T05 | **Derive the label definition; verify it reproduces exactly** |
| T06 | Synthetic generator matching the real structure |
| T07 | Loader with a validating contract check |
| T08 | Cleaning and modelling-frame assembly |
| T09 | School-disjoint splits with an enforcing leakage guard |
| T10 | Feature pipeline with missingness indicators |
| T11 | Classification metrics, at-risk-recall focused |
| T12 | Baselines, and the bar they set |
| T13 | EDA + Markdown rendering (T14 folded in) |
| T15 | CLI: check, synth, eda, baseline |
| T16 | Test suite, CI, three bug fixes |
| T17 | README and plan |
| T18 | CI fixes: venv per matrix leg, interpreter assertion, errexit |

### Phase 2a — evaluation and models (20%)

| # | Ticket | Result |
|---|---|---|
| T19 | Model registry + parameterised preprocessor | 9 models, 2 optional |
| T20 | Repeated-CV harness + paired bootstrap | spread 0.037 → 0.010 (F9) |
| T21 | `ecri cv` — 9-model comparison | **nothing beats logistic** (F8) |
| T22 | Imputation comparison | no measurable difference (F10) |
| T23 | Permutation importance | 5–6 of 22 features carry it (F12) |
| T24 | Calibration + threshold selection | **3:1 cost ⇒ flag 95%** (F11) |
| T25 | School-level context join | free-lunch unconfirmed; race out (F13) |
| T26 | Tests for phase 2a, CI, make targets | 184 tests, 94% |

### Phase 2b — our tickets (10%)

| # | Ticket | Result |
|---|---|---|
| T27 | Model persistence + provenance sidecar | bundle reproduces its CV AUC to 6 digits; 5 integrity checks |
| T28 | `rank(records, bundle, budget)` | the contract in [docs/inference.md](docs/inference.md) |
| T39 | Reproducibility gate | lockfile, pinned data, seed audit, `make reproduce`, generated README — [docs/reproducibility.md](docs/reproducibility.md) |

Building T28 found two problems no metric had shown: a blank age cell moved a
student 50 percentile points (**F14**, fixed — the deployed model has no
missingness flags, at no cost in AUC), and the model's key input is missing for
every student outside the Tier-2 subsample (**F15** — the app ranks Tier-2
readers, it does not screen a whole school).

**What phase 2a changed.** Three results reshape the remaining work:

1. **Logistic regression is the model** (F8). Every tree ensemble and the MLP
   sit within noise of it at 10 repeats. Remaining modelling tickets are
   expected to confirm this, not overturn it — and are scoped accordingly.
2. **The product is a ranking, not a flag** (F11). At any cost ratio above
   ~2:1 the cost-optimal threshold flags nearly every student. The app and the
   inference contract present a ranked queue under a support budget.
3. **Borderline results get re-run before they are written down** (F13). The
   free-lunch gain cleared noise at 5 repeats and failed at 10.

---

## Phase 2b — shipped (40%)

Ordered by dependency. The complete path from persistence to the final report
is now shipped. The deployed ranking contract is in
[docs/inference.md](docs/inference.md).

```
T27 persistence ──► T28 inference ──► T37 Streamlit app ──┐
      │                                                     │
      └──────────► T36 model card ◄── T34 fairness          ├──► T38 report ──► T39 release
                                                            │
T29 boost · T30 regression · T31 t0 features · T32 MaskMLP ─┤
T33 SHAP · T35 paper replication ───────────────────────────┘
```

### Us — 10%

#### T27 · Model persistence — 2% · ✅ shipped
joblib artefact plus a JSON sidecar: data source, git SHA, config, feature
names, CV scores, chosen threshold and the cost ratio it assumes. A saved model
with no provenance is not reusable.
*Done when:* save/load round-trips in a test; a loaded model reproduces its
recorded out-of-fold AUC to 3 dp; the sidecar refuses to load against a
different feature list.

#### T28 · Inference module — 4% · ✅ shipped
`rank(records, budget=None)` against a stable input schema. Validates inputs,
refuses unknown or leaking columns through the existing guard, and returns a
**ranked queue with percentile and calibrated probability** — not a yes/no
flag (F11). With a `budget`, returns the top-k.
*Done when:* tested on records the model never saw, including missing fields;
a record with a post-baseline column is rejected; a budget of k returns exactly
k students in score order.

#### T39 · Reproducibility pass and release — 4% · ✅ shipped

Shipped as `v0.9.0` (85 gated numbers) and released as `v1.0.0`. For
`v1.0.0` the gate grew to 383 numbers, every result the final report quotes,
and a fresh clone on the M4 reproduced all of them bit-exactly. On Linux
x86-64, XGBoost's numbers proved platform-dependent and are now gated like
thresholded counts (F16). Release steps: [RELEASING.md](RELEASING.md).

Lockfile, seed audit, `make all` from a clean clone on both the laptop and the
M4, documented runtimes, tagged `v1.0`.
*Done when:* a fresh clone reproduces the F8 table to 3 dp; every report in
`reports/` regenerates from `make all`; the README results table is generated,
not hand-typed.

### Sarvesh — 30%

#### T29 · XGBoost and LightGBM — 1.5% · ✅ shipped
Install the `boost` extra and run both through `ecri cv`. The specs already
exist in `zoo.py`. **Expectation (F8):** they are the same family as the two
gradient-boosting entries already measured below logistic, so a tie is the
likely outcome — and a fine one to report.
*Done when:* both appear in the comparison table at 10 repeats; one CI leg
installs the extra.

Every extra is installed in the Python 3.12 CI leg and in the reproduce job.
On 5-fold school-disjoint CV × 10 repeats, logistic scored **0.662 ± 0.008**,
XGBoost **0.648 ± 0.004**, and LightGBM **0.634 ± 0.008**. Neither difference
from logistic clears the paired bootstrap interval: XGBoost
**−0.007 [−0.037, +0.024]**, LightGBM **−0.018 [−0.050, +0.015]** (F19). Both
models are in the reproduction gate. An earlier 0.650 ± 0.006 for XGBoost
included T31's two empty columns.

#### T30 · Regression on raw gain — 3% · ✅ shipped
The label throws information away: it is `gain ≥ 27` (F1). Predict the gain
itself from `ECRIRawData.csv` (t=1 minus t=0 as the **target only**), then
threshold the prediction.
*Done when:* RMSE/MAE/R² reported; the thresholded regressor is compared to
direct classification on the same folds with the paired bootstrap; a test
proves no t≥0.5 value reaches the features.

`ecri gain-regression` fits a ridge regressor on the same school-disjoint
folds as every other model, paired against the same logistic regression.
Ranking by the predicted gain scores **0.666 ± 0.005** against
**0.662 ± 0.008**, a difference of **+0.003 [−0.010, +0.016]**: within noise.
The regressor's fit is RMSE **8.35 ± 0.06**, MAE **6.56 ± 0.05** and
R² **0.115 ± 0.012** (F19). An earlier version used folds that mixed schools,
so its 0.687 and 0.677 could not be compared with anything else here.

#### T31 · Richer baseline features from the raw file — 2.5% · ✅ closed: not measured at t=0
`ECRIRawData.csv` holds `SAwsS` (word study) and `SArcS` (comprehension), which
the analysis table drops. Join **t=0 rows only**.
*Done when:* the two measures are joined; `assert_no_leakage` passes; a test
proves a t≥0.5 row cannot enter the join; the effect is measured at 10 repeats.

**Outcome: the premise was wrong.** Both measures are blank for every student at
t=0 and t=0.5 and exist only at t=1 and t=2, which is outcome time, so there is
nothing to join (F17). `ecri raw-features` reports the per-time-point counts,
and the reproduction gate pins them.

#### T32 · Masked-input pre-training (the paper's MaskMLP) — 5% · ✅ shipped
Reproduce the paper's method: pre-train an MLP on randomly masked inputs with a
cosine-embedding loss between masked and unmasked embeddings, then fine-tune.
Given F5's block missingness, also try masking whole blocks (the teacher
survey, the assessment session) rather than independent cells.
*Done when:* implemented, compared against the plain MLP **and logistic** at 10
repeats, and the result stated plainly whether or not it wins. The plain MLP
already sits within noise of logistic with 3.5× its variance (F8).

Implemented as `masked_mlp` and `masked_mlp_blocks`, following the paper:
a 64-64 network, min-max inputs with −1 for missing, and a 25% cosine-alignment
mask. The blocks are learned from co-missingness. `masked_mlp_nopretrain` is
the ablation. On 5-fold school-disjoint CV × 10 repeats, MaskMLP scored
**0.622 ± 0.011** (cells) and **0.622 ± 0.014** (blocks), both decisively
below logistic's **0.662 ± 0.008**. The same network without pre-training
scored **0.635 ± 0.012**, within noise of logistic. Pre-training never helps:
cell masking ties no pre-training, and block masking is decisively worse,
**−0.011 [−0.020, −0.002]**. The objective collapses: two different students'
embeddings end with a mean cosine of 0.9997 (F18). An earlier version never
learned (0.526, training AUC 0.49); it was rewritten and gradient-checked.

#### T33 · SHAP explanations — 2.5% · ✅ shipped
Behind the `explain` extra.
*Done when:* global summary plot plus per-student explanations for logistic;
agreement with T23's permutation ranking stated (Spearman ρ), and any
disagreement explained.

`ecri explain` now writes `reports/figures/shap_summary_logistic.png`,
`reports/shap_students.csv`, and `reports/shap.md`. On the pinned real data,
SHAP and held-out permutation importance agree with Spearman **ρ = 0.809**,
and their top three are identical. The largest shifts are `grp_rate` (SHAP 8,
permutation 17), `SpEd` (15 against 6), `Tier` (21 against 14), `rcmistot`
(17 against 11) and `ORFwc` (13 against 18). All but `SpEd` sit on permutation
drops within noise of zero. The shift sentences are generated from the computed
ranks; an earlier hand-written one had `rcmistot`'s direction backwards (F20).

#### T34 · Fairness slice analysis — 3% · ✅ shipped
Per-slice AUC and recall-at-risk for `LEP`, `SpEd`, `Gender`, `Tx`, and school
free-lunch tercile. Use `evaluate.oof_frame()`, which already carries these
columns. A tool that routes support to children must not work noticeably worse
for one group.
*Done when:* a slice table with bootstrap intervals per slice; any gap larger
than the noise is called out in the model card.

`ecri fairness` writes `reports/fairness.md` and
`reports/fairness_slices.csv`. On 5-fold school-disjoint CV × 10 repeats, no
AUC gap clears its 95% bootstrap interval. At-risk recall gaps clear noise for
LEP, SpEd, the intervention arm and school free-lunch tercile; Gender is within
noise. The largest gap is SpEd=1 against the rest, **+0.271 [+0.142, +0.391]**.
The most consequential is the highest-poverty tercile, **0.438** against
**0.647** in the lowest (F21). The model card states both. An earlier version
audited a 23-input model with free lunch as an input; the command now audits
the shipped 22-input model, through the same function as the gate.

#### T35 · Replicate the paper's numbers — 4% · ✅ shipped
Compare against the published School-split and student-split results, under
the paper's own protocol. Re-test the free-lunch feature (F13) under that
protocol while there.
*Done when:* a side-by-side table with every gap explained, or documented as
unexplained.

`ecri paper-replication --all-targets` runs all five Table 1 models
(logistic regression, XGBoost, LightGBM, MLP (Zeros), MaskMLP) under the
paper's 16 inputs and missing-value handling, at 5 folds × 10 repeats, for
both reading tasks and both splits. Logistic regression lands within 0.009 of
the paper's accuracy on three settings of four. The flexible models fall short
of their published numbers, the MLPs by 0.06–0.10. FreeLunch stays within noise
in every setting (F22).

#### T36 · Model card and ethics statement — 1.5% · ✅ shipped
Intended use, population (946 Tier-2 at-risk readers, 44 schools), performance
with intervals, slice results from T34, and the limits: a 0.66-AUC ranker is a
prompt to look more closely, never a placement decision. Must state the cost
ratio behind any threshold (F11).
*Done when:* `docs/model_card.md` exists, reads its numbers from the T27
sidecar, and the app links to it.

`ecri model-card` now renders [docs/model_card.md](docs/model_card.md) from a
saved `model.json` and T34's machine-readable slice table, including the
sentences that say which slice gaps clear noise. `make model-card` trains a
10-repeat sidecar and regenerates both sources. The app (T37) links to the card
on every screen.

#### T37 · Streamlit app — 5% · ✅ shipped
The proposal's "Early Reading Risk Predictor", built on T28. **Frame it as a
ranked queue under a support budget** — "you can help N more children this
term; here they are, in order" — not a yes/no screen (F11). Show the
calibrated probability, the top drivers, the uncertainty, and the model-card
limits on screen.
*Done when:* runs from the `app` extra; loads a T27 artefact; has a budget
slider; never displays a bare flag without the cost ratio behind it.

`app/app.py` runs through `make app` (`make install` includes the `app`
extra). It uses `rank(records, budget)` directly, preserves all scope and input
notes, shows per-reader logistic contributions as non-causal context, and links
visibly to the model card.

#### T38 · Final report — 2% · ✅ shipped
Generated from the committed artefacts so it cannot drift from the code.
*Done when:* `make report` writes it, and every number traces to a reproducible
run.

`make report` first runs the reproduction gate, then renders
[docs/final_report.md](docs/final_report.md) exclusively from
`results/expected.json`. The record now holds every phase-2b result, and the
report's conclusions follow its intervals. The final report is tested
byte-for-byte against that record, so changing a displayed metric requires a
deliberate re-record.

---

## Deferred, with reasons

- **Class-imbalance handling.** 52.7% / 57.6% positive (F4) — nothing to fix
  unless the target is redefined at a stricter threshold.
- **Hyper-parameter tuning.** F8 puts every flexible model within noise of
  logistic; tuning them is optimising inside the noise band.
- **Deep tabular architectures** (TabNet, FT-Transformer). 946 labelled rows;
  T32 already covers the paper's own neural contribution.

## Compute

Heavy runs (10-repeat CV, permutation importance, MaskMLP training) can go to
a remote box rather than a laptop. Set the host once and prefix the command:

```bash
export ECRI_REMOTE=user@compute-host
ssh "$ECRI_REMOTE" 'cd ~/ecri && .venv/bin/python -m ecri.cli cv --repeats 10'
```

Put a job throttle in front of it if the box is shared, so parallel runs queue
instead of overloading it. Pin identical library versions on both machines
(`uv pip install -e ".[dev]"` from the same lockfile) and results transfer
exactly — F8's 10-repeat replication was run this way.
