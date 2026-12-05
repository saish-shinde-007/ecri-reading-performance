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
