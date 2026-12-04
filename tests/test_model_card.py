import pandas as pd

from ecri import model_card


def _fairness() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "slice": ["LEP", "SpEd"],
            "group": [1, 0],
            "n": [20, 80],
            "auc": [0.71, 0.66],
            "auc_low": [0.62, 0.57],
            "auc_high": [0.80, 0.75],
            "recall_at_risk": [0.70, 0.51],
            "recall_gap_low": [0.09, -0.29],
            "recall_gap_high": [0.30, -0.08],
            "recall_gap_verdict": ["gap clears noise", "gap clears noise"],
        }
    )


def test_model_card_renders_measurements_from_sidecar(bundle, bundle_dir):
    text = model_card.render(bundle.metadata, _fairness(), bundle_dir=bundle_dir)

    cv = bundle.metadata["cv"]
    assert f"**{cv['auc_mean']:.3f} ± {cv['auc_sd']:.3f}**" in text
    assert f"**{bundle.metadata['data']['rows']:,} labelled students**" in text
    assert f"**{bundle.metadata['data']['schools']} schools**" in text
    assert f"**{bundle.metadata['operating_points']['recommended_cost_ratio']:g}:1**" in text
    assert "not a placement system" in text
    assert "LEP" in text and "SpEd" in text
    assert "missingness flags off for deployment" in text


def test_model_card_rejects_missing_or_malformed_fairness_data(tmp_path):
    missing = tmp_path / "none.csv"
    try:
        model_card.load_fairness(missing)
    except FileNotFoundError as exc:
        assert "ecri fairness" in str(exc)
    else:
        raise AssertionError("missing fairness output should not silently make a stale card")

    bad = tmp_path / "bad.csv"
    pd.DataFrame({"slice": ["LEP"]}).to_csv(bad, index=False)
    try:
        model_card.load_fairness(bad)
    except ValueError as exc:
        assert "required columns" in str(exc)
    else:
        raise AssertionError("malformed fairness output should be rejected")
