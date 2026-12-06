import copy

import pytest

from ecri import reproduce
from ecri.models import zoo


@pytest.fixture(scope="module")
def record():
    return reproduce.load_expected()


def test_the_record_uses_the_canonical_configuration(record):
    # Editing CANONICAL without re-recording would make every comparison void.
    assert record["config"] == reproduce.CANONICAL


def test_the_record_covers_every_canonical_model(record):
    assert set(record["model_comparison"]["models"]) == set(reproduce.CANONICAL_MODELS)
    vs = record["model_comparison"]["vs_reference"]
    assert set(vs) == set(reproduce.CANONICAL_MODELS) - {reproduce.CANONICAL["reference"]}


def test_the_record_pins_the_data_it_came_from(record):
    from ecri import sources

    assert record["data"]["commit"] == sources.COMMIT
    assert record["data"]["sha256"] == sources.SHA256


def test_the_label_rule_is_recorded_as_exact(record):
    rules = record["label_rule"]
    assert rules["RMwidRS_target"]["threshold"] == 27.0
    assert rules["RMwdaRS_target"]["threshold"] == 11.0
    assert all(r["accuracy"] == 1.0 and r["n"] == 946 for r in rules.values())


def test_the_readme_table_is_generated_from_the_record(record):
    """The README results table is never hand-typed: it must equal what
    `ecri readme` renders from results/expected.json, byte for byte."""
    current = reproduce.README_PATH.read_text()
    assert reproduce.render_readme(current, record) == current


def test_an_identical_run_passes(record):
    checks, unrecorded = reproduce.compare(copy.deepcopy(record), record)
    assert checks and all(c.ok for c in checks)
    assert unrecorded == []


def test_drift_inside_the_third_decimal_passes_and_beyond_fails(record):
    actual = copy.deepcopy(record)
    actual["model_comparison"]["models"]["logistic"]["auc_mean"] += 0.0004
    assert all(c.ok for c in reproduce.compare(actual, record)[0])

    actual["model_comparison"]["models"]["logistic"]["auc_mean"] += 0.0002
    failed = [c for c in reproduce.compare(actual, record)[0] if not c.ok]
    assert [c.key for c in failed] == ["model_comparison.models.logistic.auc_mean"]
    assert "FAIL" in failed[0].line()


def test_a_flipped_verdict_fails_even_when_numbers_are_close(record):
    actual = copy.deepcopy(record)
    vs = actual["model_comparison"]["vs_reference"]["random_forest"]
    vs["decisive"] = not vs["decisive"]
    failed = [c for c in reproduce.compare(actual, record)[0] if not c.ok]
    assert [c.key for c in failed] == ["model_comparison.vs_reference.random_forest.decisive"]


def test_a_missing_number_fails(record):
    actual = copy.deepcopy(record)
    del actual["deployed_model"]["auc_sd"]
    failed = [c for c in reproduce.compare(actual, record)[0] if not c.ok]
    assert [c.key for c in failed] == ["deployed_model.auc_sd"]


def test_new_numbers_are_reported_not_failed(record):
    actual = copy.deepcopy(record)
    actual["model_comparison"]["models"]["catboost"] = {"auc_mean": 0.66}
    checks, unrecorded = reproduce.compare(actual, record)
    assert all(c.ok for c in checks)
    assert unrecorded == ["model_comparison.models.catboost.auc_mean"]


def test_the_record_covers_every_phase2b_result(record):
    assert record["format"] == reproduce.FORMAT
    assert set(reproduce.COMPARED) <= set(record)
    assert record["raw_features"]["SAwsS"]["t0"] == record["raw_features"]["SArcS"]["t0"] == 0
    assert set(record["maskmlp"]["pretraining_effect"]) == {"masked_mlp", "masked_mlp_blocks"}
    assert set(record["fairness"]) == {"LEP", "SpEd", "Gender", "Tx", "FreeLunchTercile"}
    replication = record["paper_replication"]
    assert set(replication) == {"RMwidRS_target", "RMwdaRS_target"}
    for splits in replication.values():
        assert set(splits) == {"school", "student"}
        for cell in splits.values():
            assert set(cell) == {
                "logistic",
                "xgboost",
                "lightgbm",
                "mlp_zeros",
                "maskmlp",
                "freelunch",
            }
    assert -1.0 <= record["explanations"]["spearman_rho"] <= 1.0


def test_the_gain_regressions_classifier_is_the_model_comparison_logistic(record):
    logistic = record["model_comparison"]["models"]["logistic"]
    classifier = record["gain_regression"]["classifier"]
    assert classifier["auc_mean"] == logistic["auc_mean"]
    assert classifier["auc_sd"] == logistic["auc_sd"]


def test_lists_in_the_record_compare_exactly(record):
    actual = copy.deepcopy(record)
    actual["explanations"]["shap_top"] = actual["explanations"]["shap_top"][::-1]
    failed = [c for c in reproduce.compare(actual, record)[0] if not c.ok]
    assert [c.key for c in failed] == ["explanations.shap_top"]


def test_exact_label_rule_accuracy_stays_gated_across_platforms(record):
    actual = copy.deepcopy(record)
    actual["label_rule"]["RMwidRS_target"]["accuracy"] = 0.99
    failed = [c for c in reproduce.compare(actual, record, strict=False)[0] if not c.ok]
    assert [c.key for c in failed] == ["label_rule.RMwidRS_target.accuracy"]


def test_paper_accuracy_is_a_thresholded_count(record):
    actual = copy.deepcopy(record)
    cell = actual["paper_replication"]["RMwidRS_target"]["school"]["xgboost"]
    cell["accuracy_mean"] += 1e-3
    elsewhere, _ = reproduce.compare(actual, record, strict=False)
    assert all(c.ok for c in elsewhere)
    here, _ = reproduce.compare(actual, record)
    key = "paper_replication.RMwidRS_target.school.xgboost.accuracy_mean"
    assert [c.key for c in here if not c.ok] == [key]


def test_the_gate_names_missing_extras(monkeypatch):
    # Faked, so the answer does not depend on which extras this interpreter
    # has (the 3.11/3.13 CI legs install dev only).
    problems = {"shap": "not installed"}
    monkeypatch.setattr(zoo, "load_problem", problems.get)
    assert reproduce._missing_extras() == ["explain (shap)"]
    problems["xgboost"] = "installed but cannot load (XGBoostError)"
    assert reproduce._missing_extras() == [
        "boost (xgboost: installed but cannot load (XGBoostError))",
        "explain (shap)",
    ]


@pytest.mark.parametrize(
    ("problem", "hinted"), [("not installed", False), ("installed but cannot load (OSError)", True)]
)
def test_the_gate_refuses_without_its_extras(monkeypatch, problem, hinted):
    monkeypatch.setattr(reproduce.sources, "status", lambda _: {"ECRIDataSet.csv": "ok"})
    monkeypatch.setattr(zoo, "load_problem", {"lightgbm": problem}.get)
    with pytest.raises(reproduce.ReproductionError, match="boost") as refused:
        reproduce.run()
    assert ("brew install libomp" in str(refused.value)) is hinted


def test_a_changed_configuration_is_refused(record):
    actual = copy.deepcopy(record)
    actual["config"]["repeats"] = 3
    with pytest.raises(reproduce.ReproductionError, match="not comparable"):
        reproduce.compare(actual, record)


def test_the_gate_refuses_to_run_on_the_wrong_data(tmp_path, monkeypatch):
    from ecri import paths

    monkeypatch.setattr(paths, "RAW", tmp_path)
    with pytest.raises(reproduce.ReproductionError, match="make data"):
        reproduce.run()


def test_readme_block_orders_by_auc_and_marks_verdicts(record):
    block = reproduce.readme_block(record)
    rows = [line for line in block.splitlines() if line.startswith("| ") and "---" not in line]
    names = [row.split("|")[1].strip().strip("*") for row in rows[1:]]
    assert names[0] == "Logistic regression"
    aucs = [float(row.split("|")[2].strip().strip("*").split(" ± ")[0]) for row in rows[1:]]
    assert aucs == sorted(aucs, reverse=True)
    assert "**worse**" in block and "within noise" in block
    assert "−" in block and "-0." not in block  # true minus signs, never hyphens


def test_render_readme_touches_only_the_block(record):
    text = "intro\n" + reproduce.README_START + "\nstale\n" + reproduce.README_END + "\noutro\n"
    out = reproduce.render_readme(text, record)
    assert out.startswith("intro\n") and out.endswith("\noutro\n")
    assert "stale" not in out


def test_render_readme_needs_its_markers(record):
    with pytest.raises(reproduce.ReproductionError, match="results:start"):
        reproduce.render_readme("no markers here", record)


def test_a_thresholded_count_is_gated_on_the_recording_platform(record):
    actual = copy.deepcopy(record)
    actual["model_comparison"]["models"]["random_forest"]["recall_at_risk"] += 6.7e-4
    failed = [c for c in reproduce.compare(actual, record)[0] if not c.ok]
    assert [c.key for c in failed] == ["model_comparison.models.random_forest.recall_at_risk"]


def test_a_thresholded_count_is_reported_not_failed_across_platforms(record):
    """CI on x86-64: three students near the cut flipped (6.7e-4); nothing else moved."""
    actual = copy.deepcopy(record)
    actual["model_comparison"]["models"]["random_forest"]["recall_at_risk"] += 6.7e-4
    checks, _ = reproduce.compare(actual, record, strict=False)
    assert all(c.ok for c in checks)
    reported = [c for c in checks if not c.gated and c.actual != c.expected]
    assert [c.key for c in reported] == ["model_comparison.models.random_forest.recall_at_risk"]
    assert reported[0].line().strip().startswith("info")


def test_continuous_numbers_stay_gated_across_platforms(record):
    actual = copy.deepcopy(record)
    actual["model_comparison"]["models"]["random_forest"]["auc_mean"] += 6e-4
    failed = [c for c in reproduce.compare(actual, record, strict=False)[0] if not c.ok]
    assert [c.key for c in failed] == ["model_comparison.models.random_forest.auc_mean"]


def test_xgboost_numbers_are_platform_dependent_but_its_verdict_is_not(record):
    """CI on Linux x86-64: XGBoost's AUC moved by 6e-4; its verdict held."""
    actual = copy.deepcopy(record)
    actual["model_comparison"]["models"]["xgboost"]["auc_mean"] -= 6e-4
    actual["paper_replication"]["RMwdaRS_target"]["school"]["xgboost"]["average_precision"] -= 2e-3
    elsewhere, _ = reproduce.compare(actual, record, strict=False)
    assert all(c.ok for c in elsewhere)
    assert sum(not c.within for c in elsewhere) == 2
    here, _ = reproduce.compare(actual, record)
    assert [c.key for c in here if not c.ok] == [
        "model_comparison.models.xgboost.auc_mean",
        "paper_replication.RMwdaRS_target.school.xgboost.average_precision",
    ]
    verdict = record["model_comparison"]["vs_reference"]["xgboost"]["decisive"]
    actual["model_comparison"]["vs_reference"]["xgboost"]["decisive"] = not verdict
    failed = [c for c in reproduce.compare(actual, record, strict=False)[0] if not c.ok]
    assert [c.key for c in failed] == ["model_comparison.vs_reference.xgboost.decisive"]


def test_platform_is_read_from_the_environment(record):
    assert record["environment"]["system"] == "Darwin"
    assert reproduce.same_platform(copy.deepcopy(record), record)
    other_cpu = copy.deepcopy(record)
    other_cpu["environment"]["machine"] = "x86_64"
    assert not reproduce.same_platform(other_cpu, record)
    other_os = copy.deepcopy(record)
    other_os["environment"]["system"] = "Linux"
    assert not reproduce.same_platform(other_os, record)
    # A record made before the OS was stored compares the CPU only.
    older = copy.deepcopy(record)
    del older["environment"]["system"]
    assert reproduce.same_platform(other_os, older)


def _synthetic_tables(seed: int = 5):
    import numpy as np
    import pandas as pd

    from ecri import datagen

    analysis = datagen.generate_frame(n_rows=1400, seed=seed)
    rng = np.random.default_rng(seed)
    ids = analysis["StuID"].to_numpy()
    n = len(ids)

    def gain(target: str, cut: float) -> np.ndarray:
        y = analysis[target].to_numpy()
        distance = rng.exponential(5.0, n) + 0.5
        return np.where(
            np.isnan(y), rng.normal(cut, 5.0, n), np.where(y == 1, cut + distance, cut - distance)
        )

    wid, wda = rng.normal(50, 10, n), rng.normal(20, 5, n)
    longitudinal = pd.concat(
        [
            pd.DataFrame(
                {
                    "StuID": ids,
                    "t": 0.0,
                    "RMwidRS": wid,
                    "RMwdaRS": wda,
                    "SAwsS": np.nan,
                    "SArcS": np.nan,
                }
            ),
            pd.DataFrame(
                {
                    "StuID": ids,
                    "t": 1.0,
                    "RMwidRS": wid + gain("RMwidRS_target", 27.0),
                    "RMwdaRS": wda + gain("RMwdaRS_target", 11.0),
                    "SAwsS": 500.0,
                    "SArcS": 505.0,
                }
            ),
        ],
        ignore_index=True,
    )
    meta = pd.DataFrame({"SchlID": np.arange(1, 45), "FreeLunch": np.linspace(0.1, 0.9, 44)})
    return analysis, longitudinal, meta


def test_derive_builds_every_section_on_synthetic_tables(monkeypatch):
    from ecri import loader

    analysis, longitudinal, meta = _synthetic_tables()
    monkeypatch.setattr(loader, "load_school_meta", lambda: meta)
    config = dict(reproduce.CANONICAL, n_folds=3, repeats=1, bootstrap=30, bundle_repeats=1)
    try:
        import shap  # noqa: F401

        explain = True
    except ImportError:
        explain = False
    record = reproduce.derive(
        analysis,
        longitudinal,
        config,
        models=("logistic", "masked_mlp", "masked_mlp_blocks", "masked_mlp_nopretrain", "majority"),
        paper_models=("logistic", "mlp_zeros"),
        explain=explain,
        progress=lambda message: None,
    )
    assert record["label_rule"]["RMwidRS_target"]["accuracy"] == 1.0
    assert record["raw_features"]["SAwsS"] == {"t0": 0, "t1": len(analysis)}
    assert set(record["model_comparison"]["vs_reference"]) == {
        "masked_mlp",
        "masked_mlp_blocks",
        "masked_mlp_nopretrain",
        "majority",
    }
    assert set(record["maskmlp"]["collapse"]) == {"masked_mlp", "masked_mlp_blocks"}
    gain = record["gain_regression"]
    assert gain["threshold"] == 27.0
    assert (
        gain["classifier"]["auc_mean"]
        == record["model_comparison"]["models"]["logistic"]["auc_mean"]
    )
    assert set(record["fairness"]) == {"LEP", "SpEd", "Gender", "Tx", "FreeLunchTercile"}
    assert set(record["fairness"]["FreeLunchTercile"]) == {"low", "middle", "high"}
    cell = record["paper_replication"]["RMwdaRS_target"]["student"]
    assert set(cell) == {"logistic", "mlp_zeros", "freelunch"}
    assert (record["explanations"] != {}) == explain
    json_ready = reproduce.json.dumps(record)  # every value must serialise
    assert "NaN" not in json_ready
    checks, unrecorded = reproduce.compare(record, record)
    assert all(c.ok for c in checks) and unrecorded == []
