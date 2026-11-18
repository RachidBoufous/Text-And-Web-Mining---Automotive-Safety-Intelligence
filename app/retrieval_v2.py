
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from core import normalize_query, ranked_search


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_QUERY = (
    "The steering wheel becomes extremely hard "
    "to turn and power steering assist stops working."
)


def shared_tfidf_terms(
    query,
    vectorizer,
    matrix,
    document_position,
    top_n=8,
):
    """
    Explain a cosine-similarity result using the
    highest-contributing shared TF-IDF features.

    Each contribution equals:
        query_tfidf * document_tfidf

    With L2-normalized vectors, all feature
    contributions sum to cosine similarity.
    """

    cleaned = normalize_query(query)
    query_vector = vectorizer.transform([cleaned])

    document_vector = matrix.getrow(
        int(document_position)
    )

    contributions = query_vector.multiply(
        document_vector
    ).tocoo()

    if contributions.nnz == 0:
        return []

    feature_names = (
        vectorizer.get_feature_names_out()
    )

    order = np.argsort(
        contributions.data
    )[::-1][:top_n]

    result = []

    for idx in order:
        feature_idx = int(
            contributions.col[idx]
        )

        result.append({
            "Term": feature_names[feature_idx],
            "Contribution": float(
                contributions.data[idx]
            ),
        })

    return result


def parse_component_labels(text):
    if pd.isna(text):
        return []

    return [
        item.strip()
        for item in str(text).split("|")
        if item.strip()
    ]


def display_year(value):
    return (
        str(int(value))
        if pd.notna(value)
        else "Unknown"
    )


def display_date(value):
    date = pd.to_datetime(
        value,
        errors="coerce",
    )

    return (
        date.strftime("%Y-%m-%d")
        if pd.notna(date)
        else "Unknown"
    )


def render_retrieval_v2(load_retriever):
    st.title("🔎 Similar Vehicle Complaints")

    st.write(
        "Search 70,000 historical complaints using "
        "TF-IDF and cosine similarity. Explore matching "
        "vehicle metadata and the terms that contributed "
        "to each retrieval score."
    )

    st.caption(
        "Research prototype. Do not enter personally "
        "identifying information. Original complaint "
        "narratives are not displayed."
    )

    vectorizer, matrix, mapping = load_retriever()

    if len(mapping) != matrix.shape[0]:
        st.error(
            "Retrieval matrix and metadata are misaligned."
        )
        st.stop()

    mapping = mapping.reset_index(drop=True)

    model_years = pd.to_numeric(
        mapping["model_year"],
        errors="coerce",
    )

    receipt_years = pd.to_datetime(
        mapping["received_date"],
        errors="coerce",
    ).dt.year

    if (
        model_years.notna().sum() == 0
        or receipt_years.notna().sum() == 0
    ):
        st.error(
            "Search metadata is missing valid year values."
        )
        st.stop()

    # -------------------------------------------
    # 1. Manufacturer and dependent model filters
    # -------------------------------------------

    st.subheader("Vehicle filters")

    make_values = (
        mapping["make"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    make_options = (
        ["Any manufacturer"]
        + sorted(
            make_values.unique().tolist(),
            key=str.casefold,
        )
    )

    make_col, model_col = st.columns(2)

    with make_col:
        selected_make = st.selectbox(
            "Manufacturer",
            make_options,
            key="v3_search_make",
        )

    if selected_make == "Any manufacturer":
        available_models = mapping["model"]
    else:
        matching_makes = (
            mapping["make"]
            .fillna("")
            .astype(str)
            .str.casefold()
            .eq(selected_make.casefold())
        )

        available_models = mapping.loc[
            matching_makes,
            "model",
        ]

    model_options = (
        ["Any model"]
        + sorted(
            available_models
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
            .tolist(),
            key=str.casefold,
        )
    )

    with model_col:
        selected_model = st.selectbox(
            "Model",
            model_options,
            key=f"v3_search_model_{selected_make}",
        )

    # -------------------------------------------
    # 2. Build exact component filter choices
    # -------------------------------------------

    component_lists = (
        mapping["component_labels"]
        .apply(parse_component_labels)
    )

    component_options = sorted({
        component
        for labels in component_lists
        for component in labels
    })

    # -------------------------------------------
    # 3. Search form
    # -------------------------------------------

    if "retrieval_query_text" not in st.session_state:
        st.session_state["retrieval_query_text"] = (
            DEFAULT_QUERY
        )

    with st.form("v3_retrieval_form"):

        query = st.text_area(
            "Describe the vehicle problem",
            key="retrieval_query_text",
            height=145,
            max_chars=5000,
        )

        c1, c2 = st.columns(2)

        with c1:
            selected_component = st.selectbox(
                "Recorded component category",
                ["Any component"] + component_options,
            )

            receipt_min = int(
                receipt_years.min()
            )

            receipt_max = int(
                receipt_years.max()
            )

            if receipt_min < receipt_max:
                receipt_range = st.slider(
                    "Complaint receipt years",
                    receipt_min,
                    receipt_max,
                    (receipt_min, receipt_max),
                )
            else:
                receipt_range = (
                    receipt_min,
                    receipt_max,
                )
                st.caption(
                    f"Receipt year: {receipt_min}"
                )

        with c2:
            model_min = int(model_years.min())
            model_max = int(model_years.max())

            if model_min < model_max:
                model_range = st.slider(
                    "Vehicle model years",
                    model_min,
                    model_max,
                    (model_min, model_max),
                )
            else:
                model_range = (
                    model_min,
                    model_max,
                )
                st.caption(
                    f"Model year: {model_min}"
                )

            top_k = st.slider(
                "Number of search results",
                min_value=5,
                max_value=25,
                value=10,
                step=5,
            )

        submitted = st.form_submit_button(
            "Find Similar Complaints",
            type="primary",
        )

    if not submitted:
        st.info(
            "Enter a complaint and select your filters, "
            "then click Find Similar Complaints."
        )
        return

    if not query.strip():
        st.warning("Please enter a complaint description.")
        return

    # -------------------------------------------
    # 4. Apply metadata filters
    # -------------------------------------------

    mask = np.ones(len(mapping), dtype=bool)

    if selected_make != "Any manufacturer":
        mask &= (
            mapping["make"]
            .fillna("")
            .astype(str)
            .str.casefold()
            .eq(selected_make.casefold())
            .to_numpy()
        )

    if selected_model != "Any model":
        mask &= (
            mapping["model"]
            .fillna("")
            .astype(str)
            .str.casefold()
            .eq(selected_model.casefold())
            .to_numpy()
        )

    mask &= receipt_years.between(
        receipt_range[0],
        receipt_range[1],
    ).to_numpy()

    mask &= model_years.between(
        model_range[0],
        model_range[1],
    ).to_numpy()

    if selected_component != "Any component":
        mask &= component_lists.map(
            lambda labels: selected_component in labels
        ).to_numpy()

    allowed_positions = np.flatnonzero(mask)

    if len(allowed_positions) == 0:
        st.warning(
            "No indexed complaints match the "
            "selected metadata filters."
        )
        return

    # -------------------------------------------
    # 5. Retrieve nearest lexical matches
    # -------------------------------------------

    positions, scores = ranked_search(
        query,
        vectorizer,
        matrix,
        top_k=top_k,
        allowed_indices=allowed_positions,
    )

    if len(positions) == 0:
        st.warning(
            "No positive-similarity matches were found. "
            "Try broadening the filters or changing "
            "the search description."
        )
        return

    results = (
        mapping.iloc[positions]
        .copy()
        .reset_index(drop=True)
    )

    results.insert(
        0,
        "Rank",
        np.arange(1, len(results) + 1),
    )

    results.insert(
        1,
        "Similarity",
        scores,
    )

    # -------------------------------------------
    # 6. Retrieval summary
    # -------------------------------------------

    st.divider()
    st.subheader("Search results")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Ranked matches",
        len(results),
    )

    c2.metric(
        "Filter-matching complaints",
        f"{len(allowed_positions):,}",
    )

    c3.metric(
        "Highest cosine score",
        f"{float(scores[0]):.4f}",
    )

    st.caption(
        "Similarity is calculated from normalized "
        "TF-IDF vectors. Higher means more lexical "
        "overlap; it does not indicate the probability "
        "of an identical vehicle defect."
    )

    # -------------------------------------------
    # 7. Full ranked metadata table
    # -------------------------------------------

    visible_columns = [
        "Rank",
        "Similarity",
        "complaint_id",
        "make",
        "model",
        "model_year",
        "component_labels",
        "received_date",
    ]

    st.dataframe(
        results[visible_columns].round(4),
        hide_index=True,
        use_container_width=True,
        height=365,
    )

    # -------------------------------------------
    # 8. Explain the top five matches
    # -------------------------------------------

    st.subheader("Why these complaints matched")

    st.write(
        "For each result, we show its strongest "
        "shared TF-IDF words and phrases. These "
        "features contribute mathematically to "
        "the cosine similarity ranking."
    )

    detailed_count = min(5, len(results))

    for i in range(detailed_count):

        row = results.iloc[i]

        position = int(positions[i])
        score = float(scores[i])

        vehicle = (
            f"{row['make']} {row['model']} "
            f"({display_year(row['model_year'])})"
        )

        with st.expander(
            f"#{i + 1} · {vehicle} · "
            f"Similarity {score:.4f}",
            expanded=(i == 0),
        ):

            st.write(
                "**Complaint ID:**",
                row["complaint_id"],
            )

            st.write(
                "**Received:**",
                display_date(row["received_date"]),
            )

            st.write(
                "**Recorded components:**",
                row["component_labels"],
            )

            shared_terms = shared_tfidf_terms(
                query,
                vectorizer,
                matrix,
                position,
                top_n=8,
            )

            if shared_terms:

                st.write(
                    "**Strongest shared text features**"
                )

                st.dataframe(
                    pd.DataFrame(
                        shared_terms
                    ).round(5),
                    hide_index=True,
                    use_container_width=True,
                )

            else:
                st.caption(
                    "No overlapping indexed features."
                )

            st.caption(
                "These words explain the lexical score, "
                "not the underlying mechanical cause. "
                "The original narrative is intentionally hidden."
            )

    # -------------------------------------------
    # 9. Export safe metadata
    # -------------------------------------------

    st.divider()

    export_columns = [
        "Rank",
        "Similarity",
        "complaint_id",
        "make",
        "model",
        "model_year",
        "component_labels",
        "received_date",
    ]

    csv = results[
        export_columns
    ].to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download search result metadata (CSV)",
        data=csv,
        file_name="similar_vehicle_complaints.csv",
        mime="text/csv",
    )

    st.info(
        "The CSV contains selected complaint metadata, "
        "not original narratives. Component filters "
        "restrict the searchable records but do not "
        "change the TF-IDF ranking algorithm."
    )
