import pytest

from ecri import cli, evaluate, loader, paths
from ecri.models import zoo


@pytest.fixture(autouse=True)
def force_synthetic(tmp_path, monkeypatch):
    """CI has no real CSVs; a developer's checkout might. Pin every CLI test to
    synthetic data so the assertions hold either way."""
    monkeypatch.setattr(loader.paths, "ANALYSIS_CSV", tmp_path / "absent.csv")
    monkeypatch.setattr(paths, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(paths, "FIGURES", tmp_path / "reports" / "figures")
    monkeypatch.setattr(paths, "INTERIM", tmp_path / "interim")
    monkeypatch.setattr(paths, "WRITABLE", (paths.INTERIM, paths.REPORTS, paths.FIGURES))


def test_check_passes_on_synthetic_data(capsys):
    assert cli.main(["-q", "check"]) == 0
    out = capsys.readouterr().out
    assert "leakage guard: passed" in out
    assert "synthetic" in out


def test_synth_writes_a_file(capsys):
    assert cli.main(["-q", "synth", "--rows", "400"]) == 0
    assert (paths.INTERIM / "synthetic_ECRIDataSet.csv").is_file()
    assert "400" in capsys.readouterr().out


def test_eda_writes_report_and_figures():
    assert cli.main(["-q", "eda"]) == 0
    assert (paths.REPORTS / "eda.md").is_file()
    assert len(list(paths.FIGURES.glob("*.png"))) == 4


def test_baseline_writes_a_report(capsys):
    assert cli.main(["-q", "baseline"]) == 0
    assert (paths.REPORTS / "baselines.md").is_file()
    assert "logistic" in capsys.readouterr().out


def test_baseline_repeats_report_a_spread(capsys):
    assert cli.main(["-q", "baseline", "--repeats", "3"]) == 0
    out = capsys.readouterr().out
    assert "auc_mean" in out and "auc_sd" in out


def test_target_and_strategy_overrides(capsys):
    assert cli.main(["-q", "--target", "RMwdaRS_target", "--strategy", "student", "check"]) == 0
    assert "leakage guard: passed" in capsys.readouterr().out


def test_unknown_target_rejected_by_the_parser():
    with pytest.raises(SystemExit):
        cli.main(["--target", "SAtoS", "check"])


def test_cv_compares_models_and_writes_a_report(capsys):
    assert (
        cli.main(
            ["-q", "cv", "--models", "logistic,majority", "--repeats", "1", "--bootstrap", "100"]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "paired against `logistic`" in out
    assert (paths.REPORTS / "model_comparison.md").is_file()


def test_default_model_list_names_each_skipped_model_and_why(capsys, monkeypatch):
    problems = {"xgboost": "installed but cannot load (XGBoostError)"}
    monkeypatch.setattr(zoo, "load_problem", problems.get)
    names = cli._model_names(None)
    assert "xgboost" not in names and "lightgbm" in names
    out = capsys.readouterr().out
    assert "skipping: xgboost (installed but cannot load (XGBoostError)). On macOS" in out
    assert out.count("brew install libomp") == 1


def test_cv_rejects_unknown_models():
    with pytest.raises(SystemExit):
        cli.main(["-q", "cv", "--models", "transformer"])


def test_impute_reports_a_verdict(capsys):
    assert cli.main(["-q", "impute", "--repeats", "1", "--bootstrap", "100"]) == 0
    assert "imputation choice" in capsys.readouterr().out


def test_importance_writes_a_report(capsys):
    assert cli.main(["-q", "importance", "--models", "logistic", "--repeats", "1"]) == 0
    assert (paths.REPORTS / "importance.md").is_file()
    assert "above noise" in capsys.readouterr().out


def test_fairness_writes_slice_report(capsys, monkeypatch):
    import numpy as np
    import pandas as pd

    monkeypatch.setattr(
        loader,
        "load_school_meta",
        lambda: pd.DataFrame({"SchlID": np.arange(1, 45), "FreeLunch": np.linspace(0.1, 0.9, 44)}),
    )
    fitted_on = []
    run_models = evaluate.run_models

    def spy(frame, *args, **kwargs):
        fitted_on.append(set(frame.columns))
        return run_models(frame, *args, **kwargs)

    monkeypatch.setattr(evaluate, "run_models", spy)
    assert cli.main(["-q", "fairness", "--repeats", "1", "--bootstrap", "20"]) == 0
    assert (paths.REPORTS / "fairness.md").is_file()
    slices = pd.read_csv(paths.REPORTS / "fairness_slices.csv")
    assert "FreeLunchTercile" in set(slices["slice"])
    # The audited model is the deployed one: FreeLunch labels slices, never an input.
    assert fitted_on and all("FreeLunch" not in columns for columns in fitted_on)
    out = capsys.readouterr().out
    assert "within noise" in out or "cleared noise" in out


def test_calibrate_states_its_cost_assumption(capsys):
    assert cli.main(["-q", "calibrate", "--repeats", "1", "--cost-ratio", "2"]) == 0
    out = capsys.readouterr().out
    assert "2:1" in out
    assert (paths.REPORTS / "calibration.md").is_file()


def test_school_without_metadata_exits_cleanly(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(loader.paths, "SCHOOL_META_CSV", tmp_path / "absent.csv")
    assert cli.main(["-q", "school"]) == 0
    assert "nothing to join" in capsys.readouterr().out


def test_raw_features_reports_the_t0_gap(capsys, monkeypatch, tmp_path):
    import pandas as pd

    raw = tmp_path / "raw.csv"
    pd.DataFrame(
        {
            "StuID": [1.0, 2.0, 1.0, 2.0],
            "t": [0.0, 0.0, 1.0, 1.0],
            "SAwsS": [None, None, 510.0, 515.0],
            "SArcS": [None, None, 520.0, None],
        }
    ).to_csv(raw, index=False)
    monkeypatch.setattr(paths, "LONGITUDINAL_CSV", raw)
    assert cli.main(["-q", "raw-features"]) == 0
    assert "Neither was measured at t=0" in capsys.readouterr().out
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in (paths.REPORTS / "raw_features.md").read_text().splitlines()
        if line.startswith("| t=")
    ]
    assert rows == [["t=0", "2", "0", "0"], ["t=1", "2", "2", "1"]]


def test_raw_features_without_the_raw_file_exits_cleanly(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "LONGITUDINAL_CSV", tmp_path / "absent.csv")
    assert cli.main(["-q", "raw-features"]) == 2
    assert "make data" in capsys.readouterr().err


def test_paper_replication_writes_side_by_side_report(capsys, monkeypatch):
    import numpy as np
    import pandas as pd

    from ecri import datagen

    synthetic = datagen.generate_frame(n_rows=440, seed=19)
    monkeypatch.setattr(
        loader,
        "load_analysis",
        lambda **_: loader.Dataset(frame=synthetic, source="synthetic", path=None),
    )
    monkeypatch.setattr(
        loader,
        "load_school_meta",
        lambda: pd.DataFrame({"SchlID": np.arange(1, 45), "FreeLunch": np.linspace(0.1, 0.9, 44)}),
    )
    args = ["-q", "paper-replication", "--repeats", "1", "--bootstrap", "20"]
    assert cli.main(args) == 0
    assert (paths.REPORTS / "paper_replication.md").is_file()
    assert (paths.REPORTS / "paper_replication.csv").is_file()
    assert (paths.REPORTS / "paper_freelunch.csv").is_file()
    assert "published versus replicated" in capsys.readouterr().out


def test_model_card_reads_sidecar_and_fairness_csv(bundle_dir, tmp_path, capsys):
    import pandas as pd

    fairness = tmp_path / "fairness.csv"
    pd.DataFrame(
        {
            "slice": ["LEP"],
            "group": [1],
            "n": [20],
            "auc": [0.7],
            "auc_low": [0.6],
            "auc_high": [0.8],
            "recall_at_risk": [0.7],
            "recall_gap_low": [0.1],
            "recall_gap_high": [0.3],
            "recall_gap_verdict": ["gap clears noise"],
        }
    ).to_csv(fairness, index=False)
    out = tmp_path / "model_card.md"
    args = [
        "-q",
        "model-card",
        str(bundle_dir),
        "--fairness",
        str(fairness),
        "--out",
        str(out),
    ]
    assert cli.main(args) == 0
    assert out.is_file()
    assert "from" in capsys.readouterr().out


def test_model_train_show_verify_then_rank(tmp_path, capsys):
    import pandas as pd

    bundle = tmp_path / "bundle"
    assert cli.main(["-q", "model", "train", "--repeats", "1", "--out", str(bundle)]) == 0
    assert "SYNTHETIC" in capsys.readouterr().out
    assert cli.main(["-q", "model", "show", str(bundle)]) == 0
    assert "CV AUC" in capsys.readouterr().out
    assert cli.main(["-q", "model", "verify", str(bundle), "--cv"]) == 0
    assert "agree to 3 dp" in capsys.readouterr().out

    assert cli.main(["-q", "synth", "--rows", "300", "--features-only"]) == 0
    ranked = tmp_path / "ranked.csv"
    source = str(paths.INTERIM / "synthetic_rank_input.csv")
    args = ["-q", "rank", source, "--model-dir", str(bundle), "--budget", "5", "--out", str(ranked)]
    assert cli.main(args) == 0
    assert len(pd.read_csv(ranked)) == 5
    assert "not a placement decision" in capsys.readouterr().out


def test_rank_refuses_a_labelled_file_cleanly(tmp_path, capsys):
    bundle = tmp_path / "bundle"
    cli.main(["-q", "model", "train", "--repeats", "1", "--out", str(bundle)])
    cli.main(["-q", "synth", "--rows", "300"])  # full table: outcomes included
    source = str(paths.INTERIM / "synthetic_ECRIDataSet.csv")
    assert cli.main(["-q", "rank", source, "--model-dir", str(bundle)]) == 2
    assert "reveal the outcome" in capsys.readouterr().err


def test_verify_reports_a_missing_bundle_cleanly(tmp_path, capsys):
    assert cli.main(["-q", "model", "verify", str(tmp_path / "absent")]) == 2
    assert "ecri model train" in capsys.readouterr().err


def test_readme_check_passes_on_the_committed_state(capsys):
    assert cli.main(["-q", "readme", "--check"]) == 0
    assert "matches" in capsys.readouterr().out


def test_reproduce_without_the_pinned_data_exits_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "RAW", tmp_path)
    assert cli.main(["-q", "reproduce"]) == 2
    assert "make data" in capsys.readouterr().err


def _rerun_elsewhere(monkeypatch, shift_forest_auc: float):
    """The Linux x86-64 CI run in miniature, from the committed record."""
    import copy

    from ecri import reproduce

    record = copy.deepcopy(reproduce.load_expected())
    record["environment"].update(machine="x86_64", system="Linux")
    record["model_comparison"]["models"]["xgboost"]["auc_mean"] -= 6e-4
    record["model_comparison"]["models"]["random_forest"]["auc_mean"] += shift_forest_auc
    monkeypatch.setattr(reproduce, "run", lambda **_: record)


def test_reproduce_on_another_platform_reports_xgboost_and_gates_the_rest(monkeypatch, capsys):
    _rerun_elsewhere(monkeypatch, shift_forest_auc=0.0)
    assert cli.main(["-q", "reproduce"]) == 0
    out = capsys.readouterr().out
    assert "different platform (OS or CPU)" in out
    assert "info model_comparison.models.xgboost.auc_mean" in out
    assert "all 268 gated numbers agree to 3 dp (largest difference 0.0e+00; 115 reported)" in out
    _rerun_elsewhere(monkeypatch, shift_forest_auc=6e-4)
    assert cli.main(["-q", "reproduce"]) == 1
    assert "FAIL model_comparison.models.random_forest.auc_mean" in capsys.readouterr().out
