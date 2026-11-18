
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import streamlit as st

from scipy import sparse

# --------------------------------------------------
# Application paths
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core import predict_components, ranked_search

from retrieval_v2 import render_retrieval_v2
from analytics_v2 import render_overview, render_explorer
from research_evaluation_v2 import (
    render_research_evaluation,
)

from research_pages_v2 import (
    render_topic_explorer,
    render_classifier_v2,
)

DATA_DIR = ROOT / "data" / "results"

NMF_DIR = DATA_DIR / "nmf"
CLASS_DIR = DATA_DIR / "classification"
DASH_DIR = DATA_DIR / "dashboard"

CLASS_MODEL_DIR = ROOT / "models" / "classification"
RETRIEVAL_MODEL_DIR = ROOT / "models" / "retrieval"


# --------------------------------------------------
# Streamlit configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Automotive Safety Intelligence",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Cached data and models
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def load_dashboard_data():

    makes = pd.read_csv(
        DASH_DIR / "manufacturer_counts.csv"
    )

    components = pd.read_csv(
        DASH_DIR / "component_counts.csv"
    )

    years = pd.read_csv(
        DASH_DIR / "year_counts.csv"
    )

    topics = pd.read_parquet(
        NMF_DIR / "document_topic_assignments.parquet"
    )

    topic_summary = pd.read_csv(
        NMF_DIR / "topic_summary.csv"
    )

    # Notebook 06 exported its CSV with
    # an index; discard that extra column.
    topic_summary = topic_summary.loc[
        :,
        ~topic_summary.columns.str.startswith("Unnamed:")
    ]

    classification_metrics = pd.read_csv(
        CLASS_DIR / "per_label_metrics.csv"
    )

    with open(
        CLASS_DIR / "classification_metadata.json",
        encoding="utf-8"
    ) as file:
        classification_metadata = json.load(file)

    return {
        "makes": makes,
        "components": components,
        "years": years,
        "topics": topics,
        "topic_summary": topic_summary,
        "classification_metrics": classification_metrics,
        "classification_metadata": classification_metadata,
    }


@st.cache_resource(show_spinner="Loading classifier...")
def load_classifier():

    classifier = joblib.load(
        CLASS_MODEL_DIR / "component_classifier.joblib"
    )

    vectorizer = joblib.load(
        CLASS_MODEL_DIR / "classification_tfidf.joblib"
    )

    thresholds = np.load(
        CLASS_MODEL_DIR / "component_thresholds.npy"
    )

    return classifier, vectorizer, thresholds


@st.cache_resource(show_spinner="Loading retrieval index...")
def load_retriever():

    vectorizer = joblib.load(
        RETRIEVAL_MODEL_DIR
        / "retrieval_full_tfidf.joblib"
    )

    matrix = sparse.load_npz(
        RETRIEVAL_MODEL_DIR
        / "retrieval_full_matrix.npz"
    ).tocsr()

    mapping = pd.read_parquet(
        RETRIEVAL_MODEL_DIR
        / "retrieval_full_row_mapping.parquet"
    )

    if len(mapping) != matrix.shape[0]:
        raise ValueError(
            "Retrieval index and metadata are misaligned."
        )

    if matrix.shape[1] != len(
        vectorizer.get_feature_names_out()
    ):
        raise ValueError(
            "Retrieval vectorizer dimensions do not match."
        )

    return vectorizer, matrix, mapping


# --------------------------------------------------
# Reusable visualization helper
# --------------------------------------------------

def plot_horizontal_bar(
    data,
    label_column,
    value_column,
    title,
    top_n=12,
):

    plot_data = (
        data.head(top_n)
        .sort_values(value_column)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        plot_data[label_column].astype(str),
        plot_data[value_column]
    )

    ax.set_title(title)
    ax.set_xlabel(value_column)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# Load dashboard summaries
# --------------------------------------------------

data = load_dashboard_data()

st.sidebar.title("Automotive Safety Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dataset Overview",
        "Complaint Explorer",
        "Topic Explorer",
        "Component Classifier",
        "Similar Complaints",
        "Research & Evaluation",
    ],
    key="main_navigation",
)

st.sidebar.divider()

st.sidebar.caption(
    "NHTSA ODI vehicle complaints · 70K research sample"
)

st.sidebar.caption(
    "Research prototype — not a diagnostic tool"
)


# ----------------------------------------------
# V2 analytics pages
# Preserve all existing ML pages.
# ----------------------------------------------

# ------------------------------------------
# V2 pages
# ------------------------------------------

if page == "Dataset Overview":
    render_overview()
    st.stop()

elif page == "Complaint Explorer":
    render_explorer()
    st.stop()

elif page == "Topic Explorer":
    render_topic_explorer(data)
    st.stop()

elif page == "Component Classifier":
    render_classifier_v2(
        data,
        load_classifier,
    )
    st.stop()

elif page == "Similar Complaints":
    render_retrieval_v2(load_retriever)
    st.stop()

elif page == "Research & Evaluation":
    render_research_evaluation(data)
    st.stop()

# ==================================================
# PAGE 1 — DATASET OVERVIEW
# ==================================================

if page == "Dataset Overview":

    st.title("🚗 Automotive Safety Intelligence")

    st.write(
        "Interactive exploration of U.S. vehicle safety "
        "complaints using text mining and machine learning."
    )

    makes = data["makes"]
    components = data["components"]
    years = data["years"]
    topics = data["topics"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Complaints",
        "70,000"
    )

    c2.metric(
        "Manufacturer names",
        f"{len(makes):,}"
    )

    c3.metric(
        "Discovered Topics",
        str(topics["dominant_topic"].nunique())
    )

    c4.metric(
        "Component Classifiers",
        str(
            len(
                data["classification_metadata"][
                    "target_labels"
                ]
            )
        )
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Manufacturers")

        plot_horizontal_bar(
            makes,
            "Make",
            "Complaints",
            "Most Frequent Manufacturer Names",
        )

    with right:

        st.subheader("Vehicle Components")

        plot_horizontal_bar(
            components,
            "Component",
            "Complaints",
            "Most Frequent Component Labels",
        )

    st.subheader("Complaint Receipt Years")

    year_chart = years.copy()
    year_chart["Year"] = (
        year_chart["Year"].astype(str)
    )

    st.bar_chart(
        year_chart.set_index("Year")["Complaints"]
    )

    st.info(
        "These charts describe our sampled complaints. "
        "They do not measure manufacturer reliability, "
        "vehicle defect rates, or total NHTSA incident counts."
    )

    with st.expander("View underlying aggregated tables"):

        st.write("Manufacturer counts")
        st.dataframe(makes, hide_index=True)

        st.write("Component counts")
        st.dataframe(components, hide_index=True)

        st.write("Year counts")
        st.dataframe(years, hide_index=True)


# ==================================================
# PAGE 2 — NMF TOPIC EXPLORER
# ==================================================

elif page == "Topic Explorer":

    st.title("🧠 NMF Topic Explorer")

    st.write(
        "Explore recurring language patterns discovered "
        "by unsupervised Non-negative Matrix Factorization."
    )

    topics = data["topics"].copy()
    topic_summary = data["topic_summary"].copy()

    topic_counts = (
        topics["dominant_topic"]
        .value_counts()
        .rename_axis("Topic")
        .reset_index(name="Complaints")
    )

    plot_horizontal_bar(
        topic_counts,
        "Topic",
        "Complaints",
        "Dominant Topic Distribution",
        top_n=len(topic_counts),
    )

    st.subheader("Discovered Topic Keywords")

    st.dataframe(
        topic_summary,
        hide_index=True,
        use_container_width=True,
    )

    available_topics = sorted(
        topic_summary["Topic"].astype(str).unique()
    )

    selected_topic = st.selectbox(
        "Choose a topic",
        available_topics
    )

    chosen = topic_summary.loc[
        topic_summary["Topic"] == selected_topic
    ]

    if not chosen.empty:

        st.write("**Most important terms:**")

        st.write(
            chosen["Top Words"].iloc[0]
        )

    n_assigned = int(
        (topics["dominant_topic"] == selected_topic).sum()
    )

    st.metric(
        "Complaints with this dominant topic",
        f"{n_assigned:,}"
    )

    st.subheader("Topic Share by Receipt Year")

    topics["year"] = pd.to_datetime(
        topics["received_date"],
        errors="coerce"
    ).dt.year

    yearly_shares = pd.crosstab(
        topics["year"],
        topics["dominant_topic"],
        normalize="index"
    ) * 100

    if selected_topic in yearly_shares.columns:

        st.line_chart(
            yearly_shares[[selected_topic]]
        )

    if selected_topic == "Topic 07":

        st.warning(
            "Topic 07 may be influenced by administrative "
            "and standardized reporting language. "
            "Its time trend should not be interpreted "
            "as a change in vehicle failure rates."
        )

    st.caption(
        "Topic labels are provisional. NMF weights represent "
        "relative text associations, not probabilities "
        "of particular vehicle defects."
    )


# ==================================================
# PAGE 3 — COMPONENT CLASSIFICATION
# ==================================================

elif page == "Component Classifier":

    st.title("🏷️ Vehicle Component Classifier")

    st.write(
        "Enter a complaint description to predict "
        "which supported NHTSA component categories "
        "are associated with its language."
    )

    metadata = data["classification_metadata"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Test Micro-F1",
        f"{metadata['test_micro_f1']:.4f}"
    )

    c2.metric(
        "Test Macro-F1",
        f"{metadata['test_macro_f1']:.4f}"
    )

    c3.metric(
        "Supported Labels",
        str(len(metadata["target_labels"]))
    )

    st.divider()

    st.caption(
        "Do not enter names, VINs, registration plates, "
        "addresses, phone numbers, or other personal data."
    )

    with st.form("classification_form"):

        complaint_text = st.text_area(
            "Complaint Description",
            value=(
                "The engine suddenly loses power while "
                "accelerating. The check engine warning "
                "light comes on and the vehicle stalls."
            ),
            height=160,
            max_chars=5000,
        )

        submitted = st.form_submit_button(
            "Predict Components",
            type="primary"
        )

    if submitted:

        classifier, vectorizer, thresholds = (
            load_classifier()
        )

        result = predict_components(
            complaint_text,
            vectorizer,
            classifier,
            metadata["target_labels"],
            thresholds,
        )

        if result.empty:

            st.warning(
                "The input is empty or contains "
                "no recognized vocabulary."
            )

        else:

            predicted = result[
                result["Predicted"]
            ]

            if predicted.empty:

                st.info(
                    "No supported component exceeded "
                    "its prediction threshold."
                )

            else:

                st.success(
                    "Predicted component categories: "
                    + ", ".join(predicted["Component"])
                )

            st.subheader("Model Scores")

            st.bar_chart(
                result.set_index("Component")[
                    "Model Score"
                ]
            )

            st.dataframe(
                result.round(4),
                hide_index=True,
                use_container_width=True,
            )

            st.caption(
                "The scores are not calibrated defect "
                "probabilities. Predictions concern reported "
                "component categories, not verified diagnoses."
            )

    st.divider()

    st.subheader("Held-Out Performance by Component")

    quality = data["classification_metrics"]

    st.bar_chart(
        quality.set_index("Component")["F1"]
    )

    st.dataframe(
        quality[
            ["Component", "Precision", "Recall", "F1", "Support"]
        ].round(4),
        hide_index=True,
        use_container_width=True,
    )


# ==================================================
# PAGE 4 — SIMILAR COMPLAINTS
# ==================================================

elif page == "Similar Complaints":

    st.title("🔎 Similar Complaint Search")

    st.write(
        "Find historical reports containing related "
        "words and phrases using TF-IDF cosine similarity."
    )

    st.caption(
        "Do not enter personal information. "
        "The retrieved descriptions are not displayed "
        "because the source narratives still require "
        "additional privacy review."
    )

    vectorizer, matrix, mapping = load_retriever()

    mapping = mapping.copy()

    make_options = [
        "Any manufacturer"
    ] + sorted(
        mapping["make"]
        .dropna()
        .astype(str)
        .unique()
        .tolist(),
        key=str.casefold,
    )

    years = pd.to_numeric(
        mapping["model_year"],
        errors="coerce"
    )

    min_year = int(years.min())
    max_year = int(years.max())
    if "retrieval_query_text" not in st.session_state:
                st.session_state["retrieval_query_text"] = (
                    "The steering wheel is extremely hard to turn "
                    "and the power steering stops working."
                )

    with st.form("retrieval_form"):

        query = st.text_area(
            "Describe the vehicle problem",
            key="retrieval_query_text",
            height=140,
            max_chars=5000,
        )

        c1, c2 = st.columns(2)

        with c1:

            selected_make = st.selectbox(
                "Manufacturer",
                make_options
            )

            selected_model = st.text_input(
                "Model (optional, exact name)"
            )

        with c2:

            model_year_range = st.slider(
                "Model-year range",
                min_value=min_year,
                max_value=max_year,
                value=(min_year, max_year)
            )

            top_k = st.slider(
                "Number of results",
                min_value=3,
                max_value=25,
                value=10
            )

        search_clicked = st.form_submit_button(
            "Find Similar Complaints",
            type="primary"
        )

    if search_clicked:

        mask = np.ones(
            len(mapping),
            dtype=bool
        )

        if selected_make != "Any manufacturer":

            mask &= (
                mapping["make"]
                .fillna("")
                .astype(str)
                .str.upper()
                .eq(selected_make.upper())
                .to_numpy()
            )

        if selected_model.strip():

            mask &= (
                mapping["model"]
                .fillna("")
                .astype(str)
                .str.upper()
                .eq(selected_model.strip().upper())
                .to_numpy()
            )

        mask &= (
            years.between(
                model_year_range[0],
                model_year_range[1]
            ).to_numpy()
        )

        allowed_positions = np.flatnonzero(
            mask
        )

        positions, scores = ranked_search(
            query,
            vectorizer,
            matrix,
            top_k=top_k,
            allowed_indices=allowed_positions,
        )

        if len(positions) == 0:

            st.warning(
                "No positive-similarity results were found "
                "for this query and filter combination."
            )

        else:

            results = (
                mapping.iloc[positions]
                .copy()
                .reset_index(drop=True)
            )

            results.insert(
                0,
                "Similarity",
                scores
            )

            st.success(
                f"Found {len(results)} ranked complaints."
            )

            display_columns = [
                "Similarity",
                "complaint_id",
                "make",
                "model",
                "model_year",
                "component_labels",
                "received_date",
            ]

            st.dataframe(
                results[display_columns].round(4),
                hide_index=True,
                use_container_width=True,
            )

            st.caption(
                "Cosine similarity measures similarity "
                "of the text representation; it is not "
                "a probability of the same mechanical defect."
            )

    st.divider()

    st.info(
        "This interface uses the full-corpus TF-IDF "
        "deployment index. Notebook 08's held-out "
        "retrieval evaluation uses a different index. "
        "Its scores must not be directly attributed "
        "to this 70K-document deployment index."
    )


# ==================================================
# PAGE 5 — METHODOLOGY
# ==================================================

elif page == "Methodology & Limitations":

    st.title("📚 Methodology & Limitations")

    st.subheader("Research Dataset")

    st.write(
        "The project analyzes a reproducible sample of "
        "70,000 vehicle safety complaints derived from "
        "the NHTSA Office of Defects Investigation dataset."
    )

    st.markdown(
        "[Official NHTSA datasets]"
        "(https://www.nhtsa.gov/nhtsa-datasets-and-apis)"
    )

    st.subheader("Methods")

    methods = pd.DataFrame({
        "Method": [
            "TF-IDF",
            "NMF",
            "One-vs-Rest Logistic Regression",
            "Cosine Similarity",
        ],
        "Application": [
            "Numerical text representation",
            "Unsupervised topic discovery",
            "Multi-label component prediction",
            "Similar complaint retrieval",
        ],
    })

    st.dataframe(
        methods,
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Limitations")

    st.markdown(
        """
        - NHTSA complaints are reports, not independently
          verified vehicle defect diagnoses.
        - The dataset is a 70,000-complaint research sample.
          Counts do not represent manufacturer failure rates.
        - The 2026 observation period is incomplete.
        - The classifier supports ten selected component labels.
        - NMF topics can capture reporting templates as well
          as genuine vehicle-problem language.
        - Similarity search primarily measures lexical overlap.
        - Notebook 08's automatic retrieval benchmark uses
          shared component labels as a relevance proxy.
        - Narrative privacy screening and human retrieval
          evaluation must be completed before public deployment.
        """
    )

    st.warning(
        "Research prototype only. Do not use this tool "
        "to determine whether a vehicle is safe to drive "
        "or to replace mechanical inspection."
    )
