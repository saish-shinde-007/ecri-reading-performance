import numpy as np

from ecri import paper_replication


def test_paper_protocol_has_the_stated_sixteen_inputs():
    assert len(paper_replication.PAPER_FEATURES) == 16
    assert {"Gender", "Tx", "RMwidRS", "RMwdaRS"} <= set(paper_replication.PAPER_FEATURES)


def test_paper_protocol_compares_paired_freelunch(prepared):
    schools = sorted(prepared["SchlID"].unique())
    freelunch = {
        school: rate
        for school, rate in zip(schools, np.linspace(0.1, 0.9, len(schools)), strict=True)
    }
    frame = prepared.copy()
    frame["FreeLunch"] = frame["SchlID"].map(freelunch)

    run = paper_replication.run(
        frame,
        "RMwidRS_target",
        strategy="school",
        n_folds=4,
        repeats=1,
        n_boot=30,
        seed=7,
    )

    assert set(run.results) == {"paper_protocol", "paper_protocol_plus_freelunch"}
    assert run.ap_comparison.metric == "average_precision"
    assert run.accuracy_comparison.metric == "accuracy"
    assert np.isfinite(run.ap_comparison.delta)
    row = paper_replication.side_by_side(run)
    assert row["task"] == "Word Identification"
    assert row["paper_pr_auc"] == 0.6121
    assert paper_replication.freelunch_row(run)["pr_auc_verdict"] in {
        "clears noise",
        "within noise",
    }


def test_paper_protocol_requires_free_lunch(prepared):
    frame = prepared.drop(columns=["FreeLunch"], errors="ignore")
    try:
        paper_replication.run(frame, "RMwidRS_target", strategy="student", repeats=1, n_boot=5)
    except ValueError as exc:
        assert "FreeLunch" in str(exc)
    else:
        raise AssertionError("free-lunch re-test must refuse a missing metadata join")
