import pandas as pd
import pytest

from ecri import shap_explain


def test_shap_explanations_have_global_and_student_rows(prepared, tmp_path, monkeypatch):
    pytest.importorskip("shap")
    from ecri import paths

    monkeypatch.setattr(paths, "FIGURES", tmp_path / "figures")
    monkeypatch.setattr(paths, "WRITABLE", (tmp_path / "figures",))
    result = shap_explain.run(prepared, "RMwidRS_target", seed=3, top=5)
    assert result.figure.endswith("shap_summary_logistic.png")
    assert result.summary.index.tolist()
    assert len(result.students) == len(prepared) * len(result.summary)
    assert {"feature", "shap_logit", "rank"} <= set(result.students.columns)


def test_shap_run_can_skip_the_plot_and_the_student_rows(prepared):
    pytest.importorskip("shap")
    result = shap_explain.run(prepared, "RMwidRS_target", seed=3, plot=False, students=False)
    assert result.figure == ""
    assert result.students.empty
    assert result.summary["mean_abs_shap"].is_monotonic_decreasing


def test_shap_permutation_agreement_is_one_for_same_ranking():
    table = pd.DataFrame({"mean_abs_shap": [3.0, 2.0, 1.0]}, index=["a", "b", "c"])
    permutation = pd.DataFrame({"auc_drop_mean": [3.0, 2.0, 1.0]}, index=["a", "b", "c"])
    assert shap_explain.spearman_with_permutation(table, permutation) == pytest.approx(1.0)


def test_rank_shifts_name_their_direction_and_noise():
    shap_table = pd.DataFrame({"mean_abs_shap": [4.0, 3.0, 2.0, 1.0]}, index=["a", "b", "c", "d"])
    permutation = pd.DataFrame(
        {"auc_drop_mean": [0.05, 0.04, 0.01, 0.002], "auc_drop_sd": [0.01, 0.01, 0.005, 0.004]},
        index=["a", "d", "b", "c"],
    )
    agreement = shap_explain.compare_with_permutation(shap_table, permutation, shifts=2)
    assert [s["feature"] for s in agreement["shifts"]] == ["d", "b"]
    assert agreement["noisy"] == ["c"]
    lines = [shap_explain.describe_shift(s) for s in agreement["shifts"]]
    assert lines[0] == "`d`: SHAP rank 4, permutation rank 2 (higher under permutation)"
    assert lines[1] == "`b`: SHAP rank 2, permutation rank 3 (higher under SHAP)"
    noisy = shap_explain.describe_shift(
        {"feature": "c", "shap_rank": 3, "permutation_rank": 4, "permutation_noisy": True}
    )
    assert noisy.endswith("(higher under SHAP; its permutation drop is within noise of zero)")
