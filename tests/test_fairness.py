import numpy as np
import pandas as pd

from ecri import evaluate, fairness


def test_fairness_table_has_metrics_intervals_and_verdicts():
    rng = np.random.default_rng(3)
    n = 90
    y = rng.integers(0, 2, n)
    oof = pd.DataFrame(
        {
            "y_true": y,
            "score": rng.random(n),
            "LEP": np.tile([0, 1], n // 2),
            "SpEd": np.tile([0, 1, 0], n // 3),
            "Gender": np.tile([0, 1, 1], n // 3),
            "Tx": np.tile([0, 1, 0, 1, 1], n // 5),
            "FreeLunch": np.repeat([0.1, 0.5, 0.9], n // 3),
        }
    )
    table = fairness.analyze(oof, n_boot=30, seed=4)
    assert set(table["slice"]) == set(fairness.SLICE_COLUMNS)
    assert {
        "auc_low",
        "auc_high",
        "recall_low",
        "recall_high",
        "auc_gap_verdict",
        "recall_gap_verdict",
    } <= set(table.columns)
    assert len(table) == 11


def test_free_lunch_tercile_requires_metadata():
    try:
        fairness.add_free_lunch_tercile(pd.DataFrame({"y_true": [0], "score": [0.5]}))
    except ValueError as exc:
        assert "FreeLunch" in str(exc)
    else:
        raise AssertionError("missing free-lunch metadata should be rejected")


def test_slices_audit_the_model_as_fitted_and_need_school_context(prepared):
    results, _ = evaluate.run_models(
        prepared, "RMwidRS_target", ["logistic"], n_folds=4, repeats=1, seed=5
    )
    schools = sorted(prepared["SchlID"].unique())
    meta = pd.DataFrame({"SchlID": schools, "FreeLunch": np.linspace(0.1, 0.9, len(schools))})
    table = fairness.slice_table(
        results["logistic"], prepared, "RMwidRS_target", n_boot=20, seed=5, meta=meta
    )
    assert set(table["slice"]) == set(fairness.SLICE_COLUMNS)
    assert table["n"].groupby(table["slice"]).sum().max() <= len(prepared)
    try:
        fairness.slice_table(
            results["logistic"],
            prepared,
            "RMwidRS_target",
            n_boot=5,
            meta=meta.drop(columns=["FreeLunch"]),
        )
    except FileNotFoundError as exc:
        assert "MetaData.csv" in str(exc)
    else:
        raise AssertionError("slices without school context should be refused")
