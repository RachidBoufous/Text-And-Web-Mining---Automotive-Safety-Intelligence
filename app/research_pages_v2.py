# app/research_pages_v2.py

from pathlib import Path
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core import predict_components


ROOT = Path(__file__).resolve().parent.parent
NMF_DIR = ROOT / "data" / "results" / "nmf"
CLASS_DIR = ROOT / "data" / "results" / "classification"

TOPIC_NAMES = {
    "Topic 01": "Formal complaint language",
    "Topic 02": "General driving incidents",
    "Topic 03": "Recall parts and repairs",
    "Topic 04": "Engine and mechanical faults",
    "Topic 05": "Steering and power assist",
    "Topic 06": "Recall and service concerns",
    "Topic 07": "Safety and administrative language",
    "Topic 08": "Transmission and shifting",
    "Topic 09": "Braking systems",
    "Topic 10": "Starting and battery issues",
    "Topic 11": "Doors and locks",
    "Topic 12": "Airbags and restraints",
}

EXAMPLES = {
    "Engine stalling": (
        "The engine loses power while accelerating. "
        "The check engine light appears and the vehicle stalls."
    ),
    "Steering failure": (
        "The steering wheel becomes extremely difficult to turn "
        "and the power steering assist suddenly stops working."
    ),
    "Brake failure": (
        "The brake pedal feels soft and the vehicle takes "
        "much longer than normal to stop."
    ),
    "Airbag problem": (
        "The airbag warning light stays on and the passenger "
        "airbag does not deploy during a collision."
    ),
    "Electrical problem": (
        "The battery keeps draining overnight and multiple "
        "electrical warning lights appear on the dashboard."
    ),
}


def topic_id(value):
    match = re.search(r"\d+", str(value))
    return (
        f"Topic {int(match.group()):02d}"
        if match else str(value)
    )


@st.cache_data(show_spinner=False)
def optional_csv(filename):
    path = NMF_DIR / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def topic_similarity_long():
    """
    Supports a 12x12 CSV matrix, with or without
    an exported index column.
    """
    raw = optional_csv("topic_similarity.csv")

    if raw.empty or len(raw) != 12:
        return pd.DataFrame()

    values = (
        raw.iloc[:, 1:]
        if raw.shape[1] == 13
        else raw
    )

    values = values.apply(
        pd.to_numeric, errors="coerce"
    )

    if values.shape != (12, 12) or values.isna().any().any():
        return pd.DataFrame()

    labels = [
        f"Topic {i:02d}"
        for i in range(1, 13)
    ]

    matrix = pd.DataFrame(
        values.to_numpy(),
        index=labels,
        columns=labels,
    )

    return (
        matrix.rename_axis("Topic A")
        .reset_index()
        .melt(
            id_vars="Topic A",
            var_name="Topic B",
            value_name="Similarity",
        )
    )


def render_topic_explorer(data):
    st.title("🧠 Topic Modeling Explorer")

    st.write(
        "Explore the 12 themes discovered by "
        "Non-negative Matrix Factorization (NMF)."
    )

    st.caption(
        "Topic names are provisional human interpretations "
        "of the model's vocabulary."
    )

    assignments = data["topics"].copy()
    summary = data["topic_summary"].copy()

    assignments["dominant_topic"] = (
        assignments["dominant_topic"].map(topic_id)
    )

    summary["Topic"] = summary["Topic"].map(topic_id)

    counts = (
        assignments["dominant_topic"]
        .value_counts()
        .rename_axis("Topic")
        .reset_index(name="Complaints")
    )

    counts["Theme"] = counts["Topic"].map(
        TOPIC_NAMES
    )

    counts["Share %"] = (
        counts["Complaints"]
        / len(assignments) * 100
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Discovered themes",
        len(TOPIC_NAMES),
    )

    c2.metric(
        "Analyzed complaints",
        f"{len(assignments):,}",
    )

    c3.metric(
        "Most frequent theme",
        counts.iloc[0]["Topic"],
    )

    st.subheader("Topic distribution")

    counts["Display Name"] = (
        counts["Topic"] + " · " + counts["Theme"]
    )

    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Complaints:Q",
                title="Complaints",
            ),
            y=alt.Y(
                "Display Name:N",
                sort="-x",
                title=None,
            ),
            tooltip=[
                "Topic:N",
                "Theme:N",
                alt.Tooltip(
                    "Complaints:Q",
                    format=",",
                ),
                alt.Tooltip(
                    "Share %:Q",
                    format=".2f",
                ),
            ],
        )
        .properties(height=430)
    )

    st.altair_chart(
        chart,
        use_container_width=True,
    )

    st.divider()
    st.subheader("Explore a topic")

    selected = st.selectbox(
        "Select a topic",
        list(TOPIC_NAMES),
        format_func=lambda value: (
            f"{value} — {TOPIC_NAMES[value]}"
        ),
        key="v2_selected_topic",
    )

    selected_row = summary.loc[
        summary["Topic"] == selected
    ]

    topic_count = int(
        (assignments["dominant_topic"] == selected).sum()
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Dominant complaints",
        f"{topic_count:,}",
    )

    c2.metric(
        "Share of sample",
        f"{topic_count / len(assignments) * 100:.2f}%",
    )

    if not selected_row.empty:
        terms = [
            term.strip()
            for term in str(
                selected_row["Top Words"].iloc[0]
            ).split(",")
            if term.strip()
        ]

        st.write("**Most representative words**")

        terms_df = pd.DataFrame({
            "Rank": range(1, len(terms) + 1),
            "Term": terms,
        })

        st.dataframe(
            terms_df,
            hide_index=True,
            use_container_width=True,
        )

    st.divider()
    st.subheader("Topic trends over time")

    assignments["Year"] = pd.to_datetime(
        assignments["received_date"],
        errors="coerce",
    ).dt.year

    trend = pd.crosstab(
        assignments["Year"],
        assignments["dominant_topic"],
        normalize="index",
    ).mul(100)

    trend = (
        trend.reset_index()
        .melt(
            id_vars="Year",
            var_name="Topic",
            value_name="Share %",
        )
    )

    selected_trend = trend[
        trend["Topic"] == selected
    ]

    line = (
        alt.Chart(selected_trend)
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X(
                "Year:O",
                title="Complaint receipt year",
            ),
            y=alt.Y(
                "Share %:Q",
                title="Share of sampled complaints (%)",
            ),
            tooltip=[
                "Year:O",
                "Topic:N",
                alt.Tooltip(
                    "Share %:Q",
                    format=".2f",
                ),
            ],
        )
        .properties(height=310)
    )

    st.altair_chart(
        line,
        use_container_width=True,
    )

    if selected == "Topic 07":
        st.warning(
            "Topic 07 contains administrative and "
            "reporting-related language. Excluding "
            "selected markers reduced its 2026 share "
            "from 23.35% to 18.47%, but did not eliminate "
            "the increasing trend. This does not indicate "
            "an increase in actual vehicle failure rates."
        )

    st.caption(
        "The 2026 sample is incomplete. These are "
        "relative text-pattern frequencies, not "
        "vehicle failure or safety risk rates."
    )

    st.divider()
    st.subheader("Topic similarity matrix")

    similarity = topic_similarity_long()

    if similarity.empty:
        st.info(
            "The topic-similarity CSV could not be "
            "interpreted as a 12×12 matrix."
        )
    else:
        heatmap = (
            alt.Chart(similarity)
            .mark_rect()
            .encode(
                x=alt.X("Topic B:N", title=None),
                y=alt.Y("Topic A:N", title=None),
                color=alt.Color(
                    "Similarity:Q",
                    title="Similarity",
                ),
                tooltip=[
                    "Topic A:N",
                    "Topic B:N",
                    alt.Tooltip(
                        "Similarity:Q",
                        format=".3f",
                    ),
                ],
            )
            .properties(height=410)
        )

        st.altair_chart(
            heatmap,
            use_container_width=True,
        )

    st.caption(
        "High topic similarity indicates overlapping "
        "vocabulary, not necessarily identical failures."
    )

    st.divider()
    st.subheader("NHTSA component associations")

    associations = optional_csv(
        "component_topic_associations.csv"
    )

    if associations.empty:
        st.info("No component-association table was found.")
    else:
        topic_columns = [
            col for col in associations.columns
            if col.lower() in {
                "topic", "topic_id", "topic_label"
            }
        ]

        if topic_columns:
            col = topic_columns[0]
            filtered = associations[
                associations[col].map(topic_id)
                == selected
            ]

            if filtered.empty:
                st.info(
                    "No association rows match this topic."
                )
            else:
                st.dataframe(
                    filtered,
                    hide_index=True,
                    use_container_width=True,
                )

        elif selected in associations.columns:
            st.dataframe(
                associations.sort_values(
                    selected,
                    ascending=False,
                ).head(20),
                hide_index=True,
                use_container_width=True,
            )

        else:
            st.caption(
                "Association table format requires "
                "additional column mapping."
            )

    st.info(
        "NMF discovers recurring vocabulary patterns. "
        "It does not diagnose vehicle defects."
    )


@st.cache_data(show_spinner=False)
def load_test_comparison():
    path = CLASS_DIR / "test_evaluation.csv"
    return (
        pd.read_csv(path)
        if path.exists()
        else pd.DataFrame()
    )


def render_classifier_v2(data, load_classifier):
    st.title("🏷️ Intelligent Component Classification")

    st.write(
        "Predict which of the ten supported vehicle "
        "component categories best match a description."
    )

    metadata = data["classification_metadata"]
    performance = data["classification_metrics"].copy()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Test Micro-F1",
        f"{metadata['test_micro_f1']:.4f}",
    )

    c2.metric(
        "Test Macro-F1",
        f"{metadata['test_macro_f1']:.4f}",
    )

    c3.metric(
        "Supported components",
        len(metadata["target_labels"]),
    )

    st.divider()

    st.subheader("Try the classifier")

    st.caption(
        "Use a synthetic example or enter a description "
        "without personal information."
    )

    if "v2_classifier_text" not in st.session_state:
        st.session_state["v2_classifier_text"] = (
            EXAMPLES["Engine stalling"]
        )

    def update_example():
        st.session_state["v2_classifier_text"] = (
            EXAMPLES[st.session_state["v2_example"]]
        )
        st.session_state.pop(
            "v2_classification_result", None
        )

    st.selectbox(
        "Example scenario",
        list(EXAMPLES),
        key="v2_example",
        on_change=update_example,
    )

    with st.form("v2_classification_form"):
        st.text_area(
            "Complaint description",
            height=165,
            max_chars=5000,
            key="v2_classifier_text",
        )

        submitted = st.form_submit_button(
            "Analyze Complaint",
            type="primary",
        )

    if submitted:
        classifier, vectorizer, thresholds = (
            load_classifier()
        )

        result = predict_components(
            st.session_state["v2_classifier_text"],
            vectorizer,
            classifier,
            metadata["target_labels"],
            thresholds,
        )

        st.session_state["v2_classification_result"] = (
            result
        )

    result = st.session_state.get(
        "v2_classification_result"
    )

    if result is not None:
        if result.empty:
            st.warning(
                "No recognized model vocabulary "
                "was found in the input."
            )
        else:
            predicted = result[
                result["Predicted"]
            ]

            st.subheader("Predicted component categories")

            if predicted.empty:
                st.info(
                    "None of the ten component scores "
                    "exceeded its learned threshold."
                )
            else:
                for component in predicted["Component"]:
                    st.success(component)

            st.write(
                "**Model scores and decision thresholds**"
            )

            base = alt.Chart(result).encode(
                y=alt.Y(
                    "Component:N",
                    sort=result["Component"].tolist(),
                    title=None,
                )
            )

            bars = base.mark_bar().encode(
                x=alt.X(
                    "Model Score:Q",
                    scale=alt.Scale(domain=[0, 1]),
                    title="Model score",
                ),
                color=alt.condition(
                    alt.datum.Predicted,
                    alt.value("#0D9488"),
                    alt.value("#94A3B8"),
                ),
                tooltip=[
                    "Component:N",
                    alt.Tooltip(
                        "Model Score:Q",
                        format=".4f",
                    ),
                    alt.Tooltip(
                        "Threshold:Q",
                        format=".2f",
                    ),
                    "Predicted:N",
                ],
            )

            ticks = base.mark_tick(
                color="#DC2626",
                size=19,
                thickness=3,
            ).encode(
                x="Threshold:Q",
            )

            st.altair_chart(
                (bars + ticks).properties(height=370),
                use_container_width=True,
            )

            st.caption(
                "Teal bars exceed their decision threshold; "
                "gray bars do not. Red ticks indicate "
                "each component's threshold. Scores are "
                "not calibrated defect probabilities."
            )

            with st.expander(
                "View all classification scores"
            ):
                st.dataframe(
                    result.round(4),
                    hide_index=True,
                    use_container_width=True,
                )

            def open_similar_search():
                st.session_state["main_navigation"] = (
                    "Similar Complaints"
                )
                st.session_state["retrieval_query_text"] = (
                    st.session_state["v2_classifier_text"]
                )

            st.button(
                "Find similar historical complaints",
                on_click=open_similar_search,
                type="secondary",
            )

    st.divider()
    st.subheader("Held-out evaluation")

    comparison = load_test_comparison()

    if not comparison.empty:
        columns = [
            "Model",
            "Micro Precision",
            "Micro Recall",
            "Micro F1",
            "Macro F1",
            "Exact Match",
        ]

        st.dataframe(
            comparison[
                [c for c in columns if c in comparison.columns]
            ].round(4),
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Performance by component")

    chart = (
        alt.Chart(performance)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "F1:Q",
                scale=alt.Scale(domain=[0, 1]),
                title="Held-out F1 score",
            ),
            y=alt.Y(
                "Component:N",
                sort="-x",
                title=None,
            ),
            tooltip=[
                "Component:N",
                alt.Tooltip("Precision:Q", format=".3f"),
                alt.Tooltip("Recall:Q", format=".3f"),
                alt.Tooltip("F1:Q", format=".3f"),
                alt.Tooltip("Support:Q", format=","),
            ],
        )
        .properties(height=360)
    )

    st.altair_chart(
        chart,
        use_container_width=True,
    )

    st.dataframe(
        performance[
            ["Component", "Precision", "Recall", "F1", "Support"]
        ].round(4),
        hide_index=True,
        use_container_width=True,
    )

    st.warning(
        "Predictions are text classifications, not "
        "verified mechanical diagnoses. The model supports "
        "ten selected categories, and performance differs "
        "substantially between components."
    )