import numpy as np
import pandas as pd

from ecri import fairness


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
