
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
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
def load_topic_data():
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

    return {"topics": topics, "topic_summary": topic_summary}


@st.cache_data(show_spinner=False)
def load_classification_data():
    classification_metrics = pd.read_csv(
        CLASS_DIR / "per_label_metrics.csv"
    )

    with open(
        CLASS_DIR / "classification_metadata.json",
        encoding="utf-8"
    ) as file:
        classification_metadata = json.load(file)

    return {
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


def render_page():
    if page == "Dataset Overview":
        render_overview()
    elif page == "Complaint Explorer":
        render_explorer()
    elif page == "Topic Explorer":
        render_topic_explorer(load_topic_data())
    elif page == "Component Classifier":
        render_classifier_v2(load_classification_data(), load_classifier)
    elif page == "Similar Complaints":
        render_retrieval_v2(load_retriever)
    elif page == "Research & Evaluation":
        render_research_evaluation(load_classification_data())


try:
    render_page()
except FileNotFoundError as exc:
    st.error(f"Missing dashboard artifact: {exc.filename or exc}. "
             "See the artifact setup instructions in README.md.")
