
# app/research_evaluation_v2.py

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "results"


# -------------------------------------------------
# Read exported results; refresh when files change.
# -------------------------------------------------

@st.cache_data(show_spinner=False)
def _read_csv(path_string, modification_time):
    df = pd.read_csv(path_string)

    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    return df.loc[
        :,
        ~df.columns.str.startswith("Unnamed:")
    ]


def result_table(relative_path):
    path = RESULTS / relative_path

    if not path.is_file():
        return None

    return _read_csv(
        str(path),
        path.stat().st_mtime_ns,
    )


def show_table(df, columns=None):
    if columns is not None:
        columns = [
            c for c in columns
            if c in df.columns
        ]
        df = df[columns]

    st.dataframe(
        df.round(4),
        hide_index=True,
        width="stretch",
    )


def show_missing(path):
    st.info(
        f"Result not available: "
        f"`data/results/{path}`. "
        "Export it from the relevant notebook."
    )


# -------------------------------------------------
# 1. Research workflow
# -------------------------------------------------

def render_pipeline():
    st.subheader("Research Pipeline")

    steps = pd.DataFrame([
        {
            "Stage": "01–02",
            "Activity": "Data inspection, audit and sampling",
            "Output": "70,000 unique complaints",
        },
        {
            "Stage": "03",
            "Activity": "Exploratory data analysis",
            "Output": "Descriptive statistics and charts",
        },
        {
            "Stage": "04",
            "Activity": "Text preprocessing",
            "Output": "Cleaned narrative representations",
        },
        {
            "Stage": "05",
            "Activity": "TF-IDF exploratory analysis",
            "Output": "Vocabulary and text statistics",
        },
        {
            "Stage": "06",
            "Activity": "NMF topic modeling",
            "Output": "12-topic model and assignments",
        },
        {
            "Stage": "07",
            "Activity": "Multi-label classification",
            "Output": "Ten component classifiers",
        },
        {
            "Stage": "08",
            "Activity": "Similarity search",
            "Output": "TF-IDF retrieval index",
        },
        {
            "Stage": "09",
            "Activity": "Dashboard integration",
            "Output": "Interactive Streamlit application",
        },
    ])

    show_table(steps)

    st.markdown(
        """
        **Dataset:** NHTSA Office of Defects Investigation
        vehicle owner complaints.

        **Research sample:** 70,000 unique complaints,
        selected from eligible records received during
        2020–2026.

        **Important:** This is a research sample, not
        a census of all vehicle failures or a measure
        of manufacturer reliability.
        """
    )

    st.link_button(
        "Official NHTSA Dataset",
        "https://www.nhtsa.gov/nhtsa-datasets-and-apis",
    )


# -------------------------------------------------
# 2. NMF evaluation
# -------------------------------------------------

def render_nmf():
    st.subheader("NMF Topic Modeling")

    st.write(
        "Non-negative Matrix Factorization was used "
        "to discover recurring language patterns "
        "in the complaint narratives."
    )

    comparison = result_table(
        "nmf/model_comparison.csv"
    )

    if comparison is None:
        show_missing("nmf/model_comparison.csv")
    else:
        st.write("**Topic-count experiment**")
        show_table(comparison)

        # Discover columns rather than assuming
        # a specific Notebook 06 CSV schema.
        k_col = next(
            (
                c for c in comparison.columns
                if c.lower().replace(" ", "_")
                in {
                    "k", "n_topics", "num_topics",
                    "topic_count", "topics"
                }
            ),
            None,
        )

        error_col = next(
            (
                c for c in comparison.columns
                if "validation" in c.lower()
                and "reconstruction" in c.lower()
                and "error" in c.lower()
            ),
            None,
        )

        if k_col and error_col:
            plot = comparison[
                [k_col, error_col]
            ].copy()

            plot[error_col] = pd.to_numeric(
                plot[error_col],
                errors="coerce",
            )

            plot = plot.dropna()

            if not plot.empty:
                chart = (
                    alt.Chart(plot)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X(
                            f"{k_col}:O",
                            title="Number of Topics",
                        ),
                        y=alt.Y(
                            f"{error_col}:Q",
                            title="Validation reconstruction error",
                            scale=alt.Scale(zero=False),
                        ),
                        tooltip=[
                            k_col,
                            alt.Tooltip(
                                error_col,
                                type="quantitative",
                                format=".4f",
                            ),
                        ],
                    )
                    .properties(height=300)
                )

                st.altair_chart(
                    chart,
                    width="stretch",
                )

    st.markdown(
        """
        **Our selected baseline:** 12 NMF topics.

        More topics can improve reconstruction error,
        but reconstruction quality alone does not
        determine topic interpretability or usefulness.

        Topic names in the dashboard are provisional
        interpretations, not verified component labels.
        """
    )

    st.divider()
    st.subheader("Topic 07 Sensitivity Analysis")

    sensitivity = result_table(
        "nmf/topic07_admin_sensitivity.csv"
    )

    required = {
        "Year",
        "Original Topic 07 %",
        "Topic 07 % Without Admin Markers",
    }

    if (
        sensitivity is not None
        and required.issubset(sensitivity.columns)
    ):
        show_table(sensitivity)

        trend = sensitivity[
            list(required)
        ].melt(
            id_vars="Year",
            var_name="Series",
            value_name="Share %",
        )

        trend["Year"] = trend["Year"].astype(str)

        chart = (
            alt.Chart(trend)
            .mark_line(point=True, strokeWidth=3)
            .encode(
                x=alt.X("Year:O"),
                y=alt.Y(
                    "Share %:Q",
                    title="Topic 07 share (%)",
                ),
                color="Series:N",
                tooltip=[
                    "Year:O",
                    "Series:N",
                    alt.Tooltip(
                        "Share %:Q",
                        format=".2f",
                    ),
                ],
            )
            .properties(height=320)
        )

        st.altair_chart(chart, width="stretch")

    else:
        st.info(
            "The optional Topic 07 sensitivity CSV "
            "has not been exported yet. The diagnostic "
            "was performed in Notebook 06."
        )

    st.warning(
        "Topic 07 may capture administrative or "
        "standardized reporting language. Its temporal "
        "pattern cannot be interpreted as evidence "
        "of increasing vehicle defect rates."
    )


# -------------------------------------------------
# 3. Classification evaluation
# -------------------------------------------------

def render_classification(data):
    st.subheader("Multi-Label Component Classification")

    metadata = data["classification_metadata"]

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
        "Target Categories",
        len(metadata["target_labels"]),
    )

    st.write(
        "Our supervised baseline compares a "
        "frequency-based predictor against "
        "One-vs-Rest Logistic Regression with "
        "training-only TF-IDF and validation-tuned "
        "per-component decision thresholds."
    )

    test = result_table(
        "classification/test_evaluation.csv"
    )

    if test is None:
        show_missing(
            "classification/test_evaluation.csv"
        )
    else:
        st.write("**Held-out test comparison**")
        show_table(test)

        metrics = [
            "Micro F1",
            "Macro F1",
            "Exact Match",
        ]

        if {
            "Model", *metrics
        }.issubset(test.columns):

            melted = test[
                ["Model"] + metrics
            ].melt(
                id_vars="Model",
                var_name="Metric",
                value_name="Score",
            )

            chart = (
                alt.Chart(melted)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "Metric:N",
                        title=None,
                    ),
                    xOffset="Model:N",
                    y=alt.Y(
                        "Score:Q",
                        scale=alt.Scale(domain=[0, 1]),
                    ),
                    color="Model:N",
                    tooltip=[
                        "Model:N",
                        "Metric:N",
                        alt.Tooltip(
                            "Score:Q",
                            format=".4f",
                        ),
                    ],
                )
                .properties(height=310)
            )

            st.altair_chart(
                chart,
                width="stretch",
            )

    st.divider()

    st.subheader("Per-Component Test Performance")

    per_label = data["classification_metrics"].copy()

    required = {
        "Component", "Precision",
        "Recall", "F1", "Support"
    }

    if required.issubset(per_label.columns):
        chart = (
            alt.Chart(per_label)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X(
                    "F1:Q",
                    scale=alt.Scale(domain=[0, 1]),
                ),
                y=alt.Y(
                    "Component:N",
                    sort="-x",
                    title=None,
                ),
                tooltip=[
                    "Component:N",
                    alt.Tooltip(
                        "Precision:Q",
                        format=".3f",
                    ),
                    alt.Tooltip(
                        "Recall:Q",
                        format=".3f",
                    ),
                    alt.Tooltip(
                        "F1:Q",
                        format=".3f",
                    ),
                    "Support:Q",
                ],
            )
            .properties(height=365)
        )

        st.altair_chart(
            chart,
            width="stretch",
        )

        show_table(
            per_label,
            [
                "Component", "Precision",
                "Recall", "F1", "Support"
            ],
        )

    st.divider()
    st.subheader("Threshold Selection")

    thresholds = result_table(
        "classification/threshold_selection.csv"
    )

    if thresholds is None:
        show_missing(
            "classification/threshold_selection.csv"
        )
    else:
        show_table(thresholds)

    st.divider()
    st.subheader("Additional Test Diagnostics")

    extra = result_table(
        "classification/additional_test_diagnostics.csv"
    )

    if extra is None:
        show_missing(
            "classification/additional_test_diagnostics.csv"
        )
    else:
        show_table(extra)

    st.caption(
        "Results measure agreement with recorded "
        "NHTSA component labels. They are not "
        "verified diagnoses or calibrated defect risks."
    )


# -------------------------------------------------
# 4. Retrieval evaluation
# -------------------------------------------------

def render_retrieval():
    st.subheader("Similarity Retrieval Evaluation")

    st.write(
        "Notebook 08 compares Binary Bag-of-Words "
        "and TF-IDF cosine similarity using a "
        "training-only retrieval index and "
        "held-out complaint queries."
    )

    validation = result_table(
        "retrieval/validation_retrieval_summary.csv"
    )

    test = result_table(
        "retrieval/test_retrieval_summary.csv"
    )

    if validation is None:
        show_missing(
            "retrieval/validation_retrieval_summary.csv"
        )
    else:
        st.write("**Validation results**")
        show_table(validation)

    if test is None:
        show_missing(
            "retrieval/test_retrieval_summary.csv"
        )
    else:
        st.write("**Held-out test results**")
        show_table(test)

        metric_cols = [
            "P@10", "Hit@10",
            "MRR@10", "AP@10", "NDCG@10"
        ]

        available = [
            c for c in metric_cols
            if c in test.columns
        ]

        if "Method" in test.columns and available:
            plot = test[
                ["Method"] + available
            ].melt(
                id_vars="Method",
                var_name="Metric",
                value_name="Score",
            )

            chart = (
                alt.Chart(plot)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "Metric:N",
                        title=None,
                    ),
                    xOffset="Method:N",
                    y=alt.Y(
                        "Score:Q",
                        scale=alt.Scale(domain=[0, 1]),
                    ),
                    color="Method:N",
                    tooltip=[
                        "Method:N",
                        "Metric:N",
                        alt.Tooltip(
                            "Score:Q",
                            format=".4f",
                        ),
                    ],
                )
                .properties(height=315)
            )

            st.altair_chart(
                chart,
                width="stretch",
            )

    st.warning(
        "The automatic relevance benchmark uses "
        "shared NHTSA component labels as a proxy. "
        "Matching a component does not establish "
        "that two complaints describe the same failure."
    )

    st.divider()
    st.subheader("Human Relevance Assessment")

    human = result_table(
        "retrieval/human_relevance_summary.csv"
    )

    if human is None:
        st.info(
            "Human-judged retrieval evaluation is "
            "not yet available. Complete Notebook 08's "
            "manual annotation process before reporting "
            "human relevance scores."
        )
    else:
        show_table(human)

    st.caption(
        "The dashboard's full 70K-document retrieval "
        "index is distinct from Notebook 08's "
        "training-only evaluation index. Held-out "
        "metrics do not directly measure the "
        "deployment index."
    )


# -------------------------------------------------
# 5. Reproducibility and limitations
# -------------------------------------------------

def render_reproducibility():
    st.subheader("Artifact Availability")

    paths = {
        "Prepared dataset":
            "data/processed/"
            "vehicle_complaints_70k_prepared.parquet",

        "NMF topic model":
            "models/nmf/nmf_topic_model.joblib",

        "NMF topic assignments":
            "data/results/nmf/"
            "document_topic_assignments.parquet",

        "Classifier":
            "models/classification/"
            "component_classifier.joblib",

        "Classification TF-IDF":
            "models/classification/"
            "classification_tfidf.joblib",

        "Classification thresholds":
            "models/classification/"
            "component_thresholds.npy",

        "Full retrieval vectorizer":
            "models/retrieval/"
            "retrieval_full_tfidf.joblib",

        "Full retrieval matrix":
            "models/retrieval/"
            "retrieval_full_matrix.npz",

        "Retrieval row mapping":
            "models/retrieval/"
            "retrieval_full_row_mapping.parquet",
    }

    report = []

    for name, relative_path in paths.items():
        path = ROOT / relative_path

        report.append({
            "Artifact": name,
            "Status": (
                "Present"
                if path.is_file()
                else "Missing"
            ),
            "File Size (MB)": (
                round(
                    path.stat().st_size / (1024 ** 2),
                    2,
                )
                if path.is_file()
                else None
            ),
        })

    show_table(pd.DataFrame(report))

    st.caption(
        "File presence is not proof of model correctness, "
        "content validity, or successful inference."
    )

    st.divider()
    st.subheader("Research Limitations")

    st.markdown(
        """
        - **Complaint counts are not failure rates.**
          Vehicle-population denominators are unavailable.
        - **Reports are not verified diagnoses.**
          Recorded component labels may be incomplete
          or ambiguous.
        - **2026 is incomplete.** Temporal comparisons
          need appropriate caution.
        - **NMF topics are exploratory.**
          Reporting templates may influence topics.
        - **Classification covers ten labels.**
          Other valid NHTSA categories are outside
          the model's prediction space.
        - **Model outputs are not calibrated safety
          probabilities.**
        - **Similarity is primarily lexical.**
          Shared terminology does not prove identical
          defects or failure mechanisms.
        - **Narrative privacy review is incomplete.**
          The dashboard intentionally avoids
          displaying raw complaint descriptions.
        """
    )

    st.link_button(
        "Open Official NHTSA Data Source",
        "https://www.nhtsa.gov/nhtsa-datasets-and-apis",
    )

    st.info(
        "This is an academic research prototype. "
        "It should not be used to determine whether "
        "a vehicle is safe to operate."
    )


# -------------------------------------------------
# Main research evaluation page
# -------------------------------------------------

def render_research_evaluation(data):
    st.title("📊 Research & Model Evaluation")

    st.write(
        "Explore the experimental methods, "
        "held-out results, limitations, and "
        "reproducibility artifacts behind the "
        "Automotive Safety Intelligence project."
    )

    tabs = st.tabs([
        "Research Pipeline",
        "NMF",
        "Classification",
        "Retrieval",
        "Reproducibility",
    ])

    with tabs[0]:
        render_pipeline()

    with tabs[1]:
        render_nmf()

    with tabs[2]:
        render_classification(data)

    with tabs[3]:
        render_retrieval()

    with tabs[4]:
        render_reproducibility()
