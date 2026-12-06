import numpy as np
import pytest

from ecri import paper_replication
from ecri.features import NATIVE_NAN


def test_paper_protocol_has_the_stated_sixteen_inputs():
    assert len(paper_replication.PAPER_FEATURES) == 16
    assert {"Gender", "Tx", "RMwidRS", "RMwdaRS"} <= set(paper_replication.PAPER_FEATURES)


def test_every_table1_model_has_both_tasks_and_both_splits():
    assert paper_replication.PAPER_MODELS == (
        "logistic",
        "xgboost",
        "lightgbm",
        "mlp_zeros",
        "maskmlp",
    )
    for published in paper_replication.PUBLISHED.values():
        for target in paper_replication.TASKS:
            assert set(published[target]) == {"school", "student"}
    assert paper_replication.PUBLISHED["maskmlp"]["RMwidRS_target"]["student"] == (0.6919, 0.6899)


def test_paper_specs_follow_the_stated_missing_value_handling():
    spec = paper_replication.paper_spec
    assert spec("logistic").preprocessor.fill_value == -1
    assert spec("xgboost").preprocessor is NATIVE_NAN
    zeros = spec("mlp_zeros").estimator(0)
    masked = spec("maskmlp").estimator(0)
    assert (zeros.missing_value, zeros.pretrain_epochs) == (0.0, 0)
    assert masked.missing_value == -1.0 and masked.pretrain_epochs > 0
    assert spec("logistic", include_freelunch=True).columns[-1] == "FreeLunch"
    with pytest.raises(ValueError, match="unknown paper model"):
        spec("tabnet")


def _with_freelunch(prepared):
    schools = sorted(prepared["SchlID"].unique())
    freelunch = dict(zip(schools, np.linspace(0.1, 0.9, len(schools)), strict=True))
    return prepared.assign(FreeLunch=prepared["SchlID"].map(freelunch))


def test_paper_protocol_compares_paired_freelunch(prepared):
    run = paper_replication.run(
        _with_freelunch(prepared),
        "RMwidRS_target",
        strategy="school",
        models=("logistic", "mlp_zeros"),
        n_folds=4,
        repeats=1,
        n_boot=30,
        seed=7,
    )

    assert set(run.results) == {"logistic", "mlp_zeros", "logistic_freelunch"}
    assert run.ap_comparison.metric == "average_precision"
    assert run.accuracy_comparison.metric == "accuracy"
    delta, low, high = run.freelunch_effect()
    assert low <= delta <= high
    rows = paper_replication.side_by_side(run)
    assert [r["model"] for r in rows] == ["Logistic regression", "MLP (Zeros)"]
    assert rows[0]["task"] == "Word Identification"
    assert rows[0]["paper_pr_auc"] == 0.6121
    assert rows[1]["paper_accuracy"] == 0.6725
    row = paper_replication.freelunch_row(run)
    assert row["pr_auc_delta"] == pytest.approx(delta)
    assert row["pr_auc_verdict"] in {"clears noise", "within noise"}


def test_paper_protocol_requires_free_lunch(prepared):
    frame = prepared.drop(columns=["FreeLunch"], errors="ignore")
    with pytest.raises(ValueError, match="FreeLunch"):
        paper_replication.run(frame, "RMwidRS_target", strategy="student", repeats=1, n_boot=5)


def test_paper_protocol_needs_logistic_for_the_freelunch_retest(prepared):
    with pytest.raises(ValueError, match="logistic"):
        paper_replication.run(
            _with_freelunch(prepared), "RMwidRS_target", strategy="school", models=("maskmlp",)
        )
