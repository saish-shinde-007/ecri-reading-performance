import pytest

from ecri import shap_explain

pytest.importorskip("shap")


def test_shap_explanations_have_global_and_student_rows(prepared, tmp_path, monkeypatch):
    from ecri import paths

    monkeypatch.setattr(paths, "FIGURES", tmp_path / "figures")
    monkeypatch.setattr(paths, "WRITABLE", (tmp_path / "figures",))
    result = shap_explain.run(prepared, "RMwidRS_target", seed=3, top=5)
    assert result.figure.endswith("shap_summary_logistic.png")
    assert result.summary.index.tolist()
    assert len(result.students) == len(prepared) * len(result.summary)
    assert {"feature", "shap_logit", "rank"} <= set(result.students.columns)


def test_shap_permutation_agreement_is_one_for_same_ranking():
    import pandas as pd

    table = pd.DataFrame({"mean_abs_shap": [3.0, 2.0, 1.0]}, index=["a", "b", "c"])
    permutation = pd.DataFrame({"auc_drop_mean": [3.0, 2.0, 1.0]}, index=["a", "b", "c"])
    assert shap_explain.spearman_with_permutation(table, permutation) == pytest.approx(1.0)
