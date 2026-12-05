from pathlib import Path

import numpy as np

from ecri import app_support, inference


def test_scope_and_threshold_copy_state_the_model_limits(bundle):
    scope = app_support.scope_message(bundle)
    threshold = app_support.threshold_message(bundle)
    uncertainty = app_support.performance_uncertainty_message(bundle)
    assert "Tier 2" in scope
    assert "whole-school screener" in scope
    assert "No automatic flag" in threshold
    assert "1:1" in threshold
    assert "AUC" in uncertainty
    assert "individual reader" in uncertainty


def test_local_drivers_follow_the_ranked_source_row(bundle, unseen_records):
    ranking = inference.rank(unseen_records, bundle, budget=5)
    values = app_support.feature_frame(unseen_records, bundle)
    order = app_support.ranked_input_order(bundle, values)
    drivers = app_support.local_drivers(bundle, values, int(order[0]))

    assert len(drivers) == 5
    assert list(drivers.columns) == ["feature", "direction", "logit_contribution"]
    assert set(drivers["feature"]) <= set(bundle.features)
    assert drivers["logit_contribution"].abs().is_monotonic_decreasing
    assert set(drivers["direction"]) <= {"toward adequate growth", "toward greater risk"}
    assert ranking.table["rank"].iat[0] == 1


def test_feature_frame_handles_missing_columns_as_nan(bundle, unseen_records):
    values = app_support.feature_frame(unseen_records.drop(columns=["ORFwc"]), bundle)
    assert np.isnan(values["ORFwc"]).all()


def test_streamlit_entrypoint_keeps_queue_safety_copy_visible():
    app = Path("app/app.py").read_text()
    assert "st.slider" in app
    assert "inference.rank" in app
    assert "No automatic flag" not in app  # kept in the shared, tested copy helper
    assert "scope_message" in app
    assert "notes" in app and "missing_fields" in app
    assert "Read the model card" in app
