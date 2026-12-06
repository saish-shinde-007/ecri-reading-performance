import copy

import pytest

from ecri import final_report, reproduce


@pytest.fixture()
def record():
    return reproduce.load_expected()


def test_final_report_is_generated_from_the_committed_record(record):
    assert final_report.FINAL_REPORT_PATH.read_text() == final_report.render(record)


def test_final_report_carries_the_evaluation_configuration_and_metrics(record):
    report = final_report.render(record)
    assert "5-fold\nschool-disjoint cross-validation, repeated 10 times" in report
    assert "4,000 resamples" in report
    assert "**0.662 ± 0.008**" in report
    assert "Random forest" in report
    assert "within noise" in report


def test_final_report_uses_the_record_rather_than_hard_coded_measurements(record):
    changed = copy.deepcopy(record)
    changed["model_comparison"]["models"]["logistic"]["auc_mean"] = 0.701
    assert "**0.701 ± 0.008**" in final_report.render(changed)


def test_final_report_covers_every_phase2b_result(record):
    report = final_report.render(record)
    for heading in (
        "### Boosting (T29)",
        "### The paper's MaskMLP (T32)",
        "### Regression on the raw gain (T30)",
        "### Richer baseline features (T31)",
        "### Explanations (T33)",
        "### Fairness slices (T34)",
        "### The paper's own protocol (T35)",
    ):
        assert heading in report
    assert "| t=0.5 |" in report
    assert "| Word Attack | student | MaskMLP | 0.6741 |" in report
    assert "Pre-training collapses." in report


def test_the_decision_follows_the_paired_intervals(record):
    changed = copy.deepcopy(record)
    changed["model_comparison"]["vs_reference"]["xgboost"].update(
        {"delta": 0.05, "ci_low": 0.01, "ci_high": 0.09, "decisive": True}
    )
    report = final_report.render(changed)
    assert "**XGBoost beat logistic regression decisively.**" in report
    assert "**Logistic regression is the model to ship.**" in final_report.render(record)


def test_every_extension_conclusion_follows_the_record(record):
    changed = copy.deepcopy(record)
    for diagnostics in changed["maskmlp"]["collapse"].values():
        diagnostics["pair_cosine"] = 0.42
    changed["gain_regression"]["regressor_vs_classifier"].update(
        {"delta": 0.03, "ci_low": 0.01, "ci_high": 0.05, "decisive": True}
    )
    changed["raw_features"]["SAwsS"]["t0"] = 12
    changed["model_comparison"]["vs_reference"]["lightgbm"].update(
        {"delta": 0.02, "ci_low": 0.005, "ci_high": 0.04, "decisive": True}
    )
    report = final_report.render(changed)
    assert "Pre-training collapses." not in report
    assert "short of a collapse onto one direction" in report
    assert "ranks decisively better than the classifier." in report
    assert "Baseline values exist for `SAwsS` (12)" in report
    assert "LightGBM clears noise above logistic regression." in report
    assert "With no flexible model ahead" not in report

    original = final_report.render(record)
    assert "Two more flexible models, no gain over logistic regression." in original
    assert "there is nothing to add" in original
