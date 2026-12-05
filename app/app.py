"""Streamlit entry point for the ECRI support-queue demo.

Run after ``uv sync --locked --extra app --extra dev`` with:
    streamlit run app/app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ecri import app_support, inference, paths, persist
from ecri.split import LeakageError

DEFAULT_BUNDLE = paths.MODELS / "logistic-RMwidRS_target"


@st.cache_resource(show_spinner="Loading saved ranking model…")
def load_bundle(directory: str):
    """Load once per selected model path; integrity checks run on cache fill."""
    return persist.load_bundle(directory)


def main() -> None:
    st.set_page_config(page_title="Early Reading Support Queue", page_icon="📚", layout="wide")
    st.title("Early Reading Support Queue")
    st.caption("A ranked review queue under a stated support budget — never a placement decision.")

    with st.sidebar:
        st.header("Support capacity")
        budget = st.slider(
            "Readers you can support this term", min_value=1, max_value=200, value=30
        )
        directory = st.text_input("Saved model folder", value=str(DEFAULT_BUNDLE))
        st.link_button("Read the model card", app_support.MODEL_CARD_URL, use_container_width=True)

    try:
        bundle = load_bundle(directory)
    except (FileNotFoundError, persist.IntegrityError) as error:
        st.error(f"Could not load a saved model: {error}")
        st.info("Run `make model` first, then enter its bundle folder above.")
        return

    if bundle.metadata["data"]["source"] != "real":
        st.warning(
            "This saved model was trained on synthetic data. Its scores are for interface testing, "
            "not decisions about students."
        )
    st.warning(app_support.scope_message(bundle), icon="⚠️")
    st.info(app_support.threshold_message(bundle), icon="ℹ️")
    st.info(app_support.performance_uncertainty_message(bundle), icon="📊")

    upload = st.file_uploader("Students CSV", type="csv")
    st.caption(
        "The file may include StuID and baseline inputs. Outcome labels and post-baseline "
        "values are refused; unrelated columns are reported and ignored."
    )
    if upload is None:
        st.markdown(
            "Start with `ecri synth --features-only` for a safe example input. "
            "The model card and the scope warning apply before any score is shown."
        )
        return

    try:
        records = pd.read_csv(upload)
        ranking = inference.rank(records, bundle, budget=budget, ignore_unknown=True)
        values = app_support.feature_frame(records, bundle)
        source_order = app_support.ranked_input_order(bundle, values)
    except (
        ValueError,
        TypeError,
        pd.errors.ParserError,
        inference.InputError,
        LeakageError,
    ) as error:
        st.error(str(error))
        return

    st.subheader(f"Review queue — top {len(ranking.table)} of {ranking.n_scored} reader(s)")
    st.caption(
        "`p_adequate_growth` is a calibrated probability of adequate growth. `risk_percentile=90` "
        "means the reader is ranked riskier than 90% of the model's evaluation population."
    )
    for warning in ranking.warnings:
        st.warning(warning)

    shown = ranking.table.copy()
    st.dataframe(shown, use_container_width=True, hide_index=True)
    st.download_button(
        "Download this review queue as CSV",
        data=shown.to_csv(index=False),
        file_name="reading_support_queue.csv",
        mime="text/csv",
    )

    if shown.empty:
        return
    st.subheader("Top model drivers for one reader")
    selected_rank = st.selectbox("Queue rank", options=shown["rank"].tolist())
    source_row = int(source_order[int(selected_rank) - 1])
    drivers = app_support.local_drivers(bundle, values, source_row)
    st.caption(
        "These are model contributions, not causes: positive values move the model toward adequate "
        "growth and negative values toward greater risk. They are shown with uncertainty "
        "notes, not as a decision rule."
    )
    st.dataframe(drivers.round(3), use_container_width=True, hide_index=True)

    with st.expander("Limits, uncertainty, and safe use", expanded=True):
        st.markdown(
            "- The model is grounded for Tier-2 readers with a baseline Woodcock score, not an "
            "entire school.\n"
            "- Keep `notes` and `missing_fields` in the review conversation; they identify "
            "weaker-ground scores.\n"
            "- Review current assessment and educator evidence before acting. Do not use this "
            "queue for placement, diagnosis, or denial of support."
        )
        st.link_button("Open the full model card", app_support.MODEL_CARD_URL)


if __name__ == "__main__":
    main()
