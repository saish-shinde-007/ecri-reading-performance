# Reproducibility

Every number this project reports depends on three things only: the data, the
software environment, and the seed. Each is pinned, and `make reproduce`
re-derives the headline numbers to show nothing else has crept in.

```bash
make install         # the exact environment in uv.lock
make data            # the exact bytes, verified
make reproduce       # re-derive and compare with results/expected.json
make release-check   # all of it, plus lint and tests — the pre-tag gate
```

## 1. Data: pinned to a commit and verified by sha256

`make data` downloads from commit `7168d48` of
[ecri-data/ECRI-Dataset](https://github.com/ecri-data/ECRI-Dataset) (the
repo's last commit, 2024-08-19), not from `main`. It refuses any file whose
sha256 differs from the pin:

| File | sha256 (first 16) |
|---|---|
| `ECRIDataSet.csv` | `1883c5796132cfb5` |
| `ECRIRawData.csv` | `ca214ae9397b313b` |
| `MetaData.csv` | `aae2184080c30b7b` |

The pins are in `src/ecri/sources.py`. `python tools/fetch_data.py --check`
verifies local copies without touching the network. The reproduction gate
checks them before computing anything, so a data problem reports itself as a
data problem rather than as a changed result.

## 2. Environment: locked

`uv.lock` pins every package, direct and transitive. `make install` runs
`uv sync --locked`, which installs exactly the lock and fails if
`pyproject.toml` has changed without re-locking. CI installs the same way.

The canonical interpreter is **Python 3.12** (`.python-version`). All recorded
numbers were produced with:

| Package | Version |
|---|---|
| numpy | 2.5.4 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| xgboost (`boost`) | 3.4.1 |
| lightgbm (`boost`) | 4.7.0 |
| shap (`explain`) | 0.54.1 |

On Python 3.11 the lock forks to numpy 2.4.6 and scipy 1.17.1, because numpy
2.5 dropped 3.11. CI tests that fork, but no recorded number comes from it.

One dependency sits outside the lock. On macOS the XGBoost and LightGBM wheels
load the OpenMP runtime from Homebrew, so run `brew install libomp` once
(Linux wheels use the system's). Without it both packages install but fail to
import: `ecri cv` and `ecri paper-replication` skip the two models and print
why, and `ecri reproduce` refuses to run rather than record a smaller set.

## 3. Seeds: audited, and the audit is a test

Every place randomness enters, and where its seed comes from
(`config.seed` = 20260101):

| Where | Seed |
|---|---|
| CV fold plans (`split.cv_folds`) | `config.seed + repeat` |
| single train/test split (`split.make_split`) | `config.seed` |
| every estimator (`models/zoo.py`) | `config.seed + 100·repeat + fold` |
| paired bootstrap (`evaluate.paired_bootstrap`) | `config.seed` |
| permutation importance (`interpret`) | `config.seed + fold` |
| synthetic data (`datagen`) | `config.seed`, or the caller's |
| model probe (`persist`) | `PROBE_SEED` = 424242 |
| iterative imputer | 0 |
| Platt calibration | none needed: a deterministic solver |

`tests/test_determinism.py` holds the audit in place:

- a **static scan** fails the build on any unseeded randomness: `default_rng()`,
  numpy's global state, `random_state=None`, or the stdlib `random` module;
- the **same seed gives bit-identical** out-of-fold scores for every estimator
  family, and a different seed gives different folds;
- results are **independent of `PYTHONHASHSEED`**, checked across processes, so
  nothing depends on set or dict iteration order.

The audit found one problem. The random forest was not bit-reproducible with
`n_jobs=2`: two runs with the same seed differed by 1.1e-16. scikit-learn sums
the trees' votes in whatever order the threads finish, and floating-point
addition isn't associative. No reported number moved, since AUC agreed to 12
decimals, but every estimator now runs single-threaded so that the same inputs
give the same output, exactly.

## 4. The gate: `make reproduce`

`ecri reproduce` re-derives, from the pinned data, every number the final
report quotes:

- the **label rule** (F1): both thresholds, and that they hold exactly;
- the **14-model comparison** at 10 repeats (F8, plus T29's boosters and
  T32's three MaskMLP variants): every model's AUC, SD, average precision,
  at-risk recall and Brier score, plus every paired interval against logistic
  regression and its verdict;
- the **deployed model's** cross-validated AUC (T27);
- the **raw-file availability counts** behind T31 (F17);
- **MaskMLP's** pre-training effect against its no-pre-training ablation, its
  collapse diagnostics and its learned co-missingness blocks (T32, F18);
- the **gain regression** against direct classification on the same folds
  (T30, F19);
- the **fairness slices**: every group's AUC, at-risk recall and both gap
  intervals (T34, F21);
- the **paper-protocol replication**: all five Table 1 models, both tasks, both
  splits, and the paired free-lunch re-test (T35, F22);
- **SHAP against permutation importance**: Spearman ρ, both top-five lists and
  the largest rank shifts (T33, F20).

`ecri reproduce` needs the `boost` and `explain` extras, which `make install`
includes; it names any that are missing or fail to import (§2) rather than
recording a smaller set.

It compares each value with `results/expected.json`, the committed record:

| Situation | Result |
|---|---|
| a number moves by more than 0.0005 | **fail**: names the number, old → new |
| a "clears noise" verdict flips | **fail**, even if the numbers stay close |
| a list changes (a top-five ranking, a learned block) | **fail**: lists compare exactly |
| a recorded number is missing | **fail** |
| a number not in the record appears | reported, not failed |
| a thresholded count (at-risk recall, accuracy, or a gap in either) or any XGBoost number moves, on a **different platform** (OS or CPU) from the record | reported, not failed (§5); verdicts and lists stay gated |
| the canonical configuration changed | refused: the numbers aren't comparable |
| the data differs from the pins | refused before anything runs |

`ecri reproduce --write` re-records deliberately and lists what moved.
RELEASING.md says when that is legitimate: never without a written reason in
`docs/findings.md`.

**The README results table is generated** from the same record by
`ecri readme`, and `tests/test_reproduce.py` fails if the README and the record
ever disagree. They already had: after the F14 re-run, the hand-typed table
still showed the MLP at 0.617 ± 0.028 (it is 0.620 ± 0.026), and four
intervals were 0.001 stale.

## 5. Where it has been reproduced

The `v1.0.0` record was made on the laptop. Each check below is a fresh `git
clone`, then `make install`, `make data`, `make release-check` and every target
of `make all`. CI also runs `ecri reproduce` on Linux for every pull request.

| Machine | Platform | Python | Gated numbers | Largest difference |
|---|---|---|---|---|
| Laptop (M1 Air, 8 cores): the record | macOS, arm64 | 3.12.9 | 383 | — |
| Compute box (M4, 12 cores; the job held to 2) | macOS, arm64 | 3.12.3 | 383 of 383 agree | **0.0** |
| CI runner (GitHub Actions) | Linux, x86-64 | 3.12.16 | 268 of 268 agree; 115 platform-dependent numbers reported | within 5e-4 |

**On the same platform it is bit-exact.** The laptop and the M4 differ in chip,
core count, thread count, macOS version and Python patch version, yet all 383
numbers match to the last stored digit, as all 85 did for `v0.9.0`.

**On Linux x86-64, two kinds of number move, and no conclusion does.**

*Thresholded counts.* For `v0.9.0`, the random forest's at-risk recall moved by
+6.7e-4 while everything continuous held. The cause is how the forest gets
built, not how it predicts:

- Tree construction picks the best split by comparing impurity
  improvements. When two candidate splits nearly tie, the different rounding
  of intermediate sums on x86-64 and on ARM can pick different ones. A
  changed tree moves a student's score by up to 1/500, one tree's worth.
- At-risk recall is a count of students below a fixed cut of 0.5. On the
  real data, 29 at-risk student-repeats have a forest score within 0.001 of
  that cut, and 145 within 0.005.
- One flip moves the 10-repeat recall by 0.000224. The observed +6.7e-4 is
  three flips.

AUC barely notices, because it depends on rank order, not on which side of a
cut a score lands.

*XGBoost.* For `v1.0.0`, XGBoost's numbers moved past the tolerance: in the
model comparison its AUC by −6.0e-4 and its SD by −6.9e-4, and under the
paper's protocol its average precision by up to 2.1e-3 and that number's SD by
up to 2.5e-3 (its accuracy, a thresholded count, by up to 6.7e-3). Every other
model held, LightGBM and MaskMLP included. XGBoost does not give the same
model on every platform when it subsamples rows or columns, as users have
reported across operating systems
([XGBoost forum](https://discuss.xgboost.ai/t/colsample-by-tree-leads-to-not-reproducible-model-across-machines-mac-os-windows/1709)),
and its spec subsamples both (`subsample` and `colsample_bytree` are 0.8).
LightGBM draws its subsamples with its own generator. Boosting then carries
any early difference forward, because each tree fits the errors of the trees
before it. XGBoost's verdict held: it is within noise of logistic regression
on both platforms.

So **thresholded counts and every XGBoost number are gated on the platform the
record was made on** (the same OS and CPU), where they are bit-exact, and
**reported elsewhere**. Every other number, every verdict and every list is
gated everywhere, and every conclusion the project draws rests on those. To
make the record on another platform instead, re-record there with `--write`.

Under this rule the Linux run gates 268 numbers and reports 115: the 100
thresholded counts and XGBoost's 15 other numbers. All 268 agree within the
5e-4 tolerance.

## 6. How long it takes

From a fresh clone on the M4 (12 cores; the job held to 2), uv's package cache
already warm:

| Step | Time |
|---|---|
| `make install` | 1 s |
| `make data` | 1 s |
| `make release-check` (lint, the test suite, checksums, label rule, README and report checks, reproduction) | 661 s |
| `make all` | **615 s** |
| &nbsp;&nbsp;check · eda · baseline · raw-features | 1 · 1 · 1 · 1 s |
| &nbsp;&nbsp;cv (14 models, 5 repeats) | 61 s |
| &nbsp;&nbsp;maskmlp (three variants, 10 repeats) · gain-regression | 63 · 7 s |
| &nbsp;&nbsp;impute · importance · explain | 10 · 56 · 10 s |
| &nbsp;&nbsp;calibrate · school | 2 · 7 s |
| &nbsp;&nbsp;paper-replication (five models, two tasks, two splits) | 128 s |
| &nbsp;&nbsp;model-card (fairness, a 10-repeat bundle, the card) | 267 s |

`make all` regenerates the 13 reports and 4 tables in `reports/`, eight
figures, the saved model and the model card. The M4's model card matched the
committed one apart from its provenance line (commit and timestamp). The
reproduction step on its own took about 9 minutes on the M4, about 20 on the
laptop, and 27 on a GitHub Actions runner.
