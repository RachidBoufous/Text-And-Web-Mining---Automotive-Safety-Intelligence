
from pathlib import Path
from collections import Counter
from itertools import combinations

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "data" / "processed"
    / "vehicle_complaints_70k_prepared.parquet"
)

COLUMNS = [
    "complaint_id",
    "make",
    "model",
    "model_year",
    "received_date",
    "component_labels",
    "crash_reported",
    "fire_reported",
    "reported_injuries",
    "reported_deaths",
]


@st.cache_data(show_spinner="Loading complaint metadata...")
def load_complaints():
    df = pd.read_parquet(
        DATA_PATH,
        columns=COLUMNS,
    )

    assert len(df) == 70_000
    assert df["complaint_id"].is_unique

    df["complaint_id"] = (
        df["complaint_id"].astype(str)
    )

    for col in ["make", "model"]:
        df[col] = (
            df[col]
            .fillna("UNKNOWN")
            .astype(str)
            .str.strip()
        )

    df["received_date"] = pd.to_datetime(
        df["received_date"],
        errors="coerce",
    )

    df["received_year"] = (
        df["received_date"].dt.year
    )

    df["model_year"] = pd.to_numeric(
        df["model_year"],
        errors="coerce",
    )

    df["component_labels"] = (
        df["component_labels"]
        .fillna("")
        .astype(str)
    )

    df["components"] = df["component_labels"].map(
        lambda text: sorted({
            x.strip()
            for x in text.split("|")
            if x.strip()
        })
    )

    for col in ["crash_reported", "fire_reported"]:
        df[col + "_flag"] = (
            df[col]
            .astype("string")
            .str.lower()
            .str.strip()
            .isin(["1", "true", "yes", "y"])
        )

    return df


def filter_controls(df, prefix):
    st.markdown("### Filters")

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)

        makes = sorted(
            df["make"].unique().tolist()
        )

        with c1:
            selected_make = st.selectbox(
                "Manufacturer",
                ["All manufacturers"] + makes,
                key=f"{prefix}_make",
            )

        available_models = df

        if selected_make != "All manufacturers":
            available_models = df[
                df["make"] == selected_make
            ]

        with c2:
            models = sorted(
                available_models["model"]
                .dropna()
                .unique()
                .tolist()
            )

            selected_model = st.selectbox(
                "Model",
                ["All models"] + models,
                key=f"{prefix}_model_{selected_make}",
            )

        years = df["received_year"].dropna()

        first_year = int(years.min())
        last_year = int(years.max())

        with c3:
            selected_years = st.slider(
                "Receipt years",
                min_value=first_year,
                max_value=last_year,
                value=(first_year, last_year),
                key=f"{prefix}_years",
            )

        all_components = sorted({
            component
            for values in df["components"]
            for component in values
        })

        with c4:
            selected_component = st.selectbox(
                "Vehicle component",
                ["All components"] + all_components,
                key=f"{prefix}_component",
            )

    mask = df["received_year"].between(
        selected_years[0],
        selected_years[1],
    )

    if selected_make != "All manufacturers":
        mask &= df["make"].eq(selected_make)

    if selected_model != "All models":
        mask &= df["model"].eq(selected_model)

    if selected_component != "All components":
        mask &= df["components"].map(
            lambda labels: selected_component in labels
        )

    return df.loc[mask].copy()


def bar_chart(counts, title, height=330):
    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y(
                "category:N",
                sort="-x",
                title=None,
            ),
            x=alt.X(
                "Complaints:Q",
                title="Sampled complaints",
            ),
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip(
                    "Complaints:Q",
                    format=",",
                ),
            ],
        )
        .properties(
            title=title,
            height=height,
        )
    )

    st.altair_chart(
        chart,
        use_container_width=True,
    )


def render_overview():
    st.title("🚗 Automotive Safety Intelligence")

    st.caption(
        "Interactive exploration of 70,000 "
        "NHTSA vehicle safety complaints."
    )

    df = load_complaints()
    selected = filter_controls(df, "overview")

    if selected.empty:
        st.warning("No complaints match these filters.")
        return

    unique_components = {
        value
        for labels in selected["components"]
        for value in labels
    }

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Matching complaints",
        f"{len(selected):,}",
    )

    c2.metric(
        "Manufacturer names",
        f"{selected['make'].nunique():,}",
    )

    c3.metric(
        "Component categories",
        f"{len(unique_components):,}",
    )

    c4.metric(
        "Reported crash flags",
        f"{selected['crash_reported_flag'].sum():,}",
    )

    st.caption(
        f"Showing {len(selected):,} of "
        f"{len(df):,} sampled complaints. "
        "Counts are not vehicle failure rates."
    )

    st.divider()

    makes = (
        selected["make"]
        .value_counts()
        .head(12)
        .rename_axis("category")
        .reset_index(name="Complaints")
    )

    exploded_components = (
        selected["components"]
        .explode()
        .dropna()
    )

    component_counts = (
        exploded_components
        .value_counts()
        .head(12)
        .rename_axis("category")
        .reset_index(name="Complaints")
    )

    left, right = st.columns(2)

    with left:
        bar_chart(
            makes,
            "Most frequent manufacturers",
        )

    with right:
        bar_chart(
            component_counts,
            "Most frequent component labels",
        )

    st.subheader("Complaints by Receipt Year")

    year_counts = (
        selected["received_year"]
        .value_counts()
        .sort_index()
        .rename_axis("year")
        .reset_index(name="Complaints")
    )

    year_counts["year"] = (
        year_counts["year"].astype(str)
    )

    year_chart = (
        alt.Chart(year_counts)
        .mark_bar(cornerRadiusTopLeft=4,
                  cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "year:O",
                title="Receipt year",
            ),
            y=alt.Y(
                "Complaints:Q",
                title="Sampled complaints",
            ),
            tooltip=[
                alt.Tooltip("year:O"),
                alt.Tooltip(
                    "Complaints:Q",
                    format=",",
                ),
            ],
        )
        .properties(height=290)
    )

    st.altair_chart(
        year_chart,
        use_container_width=True,
    )

    st.caption(
        "The 2026 observation period is incomplete. "
        "Yearly sample counts should not be treated "
        "as population-level complaint trends."
    )

    st.divider()
    st.subheader("Manufacturer × Component Analysis")

    st.write(
        "This heatmap shows component-label frequencies "
        "within the most common manufacturers in the "
        "currently filtered sample."
    )

    expanded = (
        selected[["make", "components"]]
        .explode("components")
        .rename(columns={"components": "component"})
    )

    expanded = expanded[
        expanded["component"].notna()
        & expanded["component"].ne("UNKNOWN OR OTHER")
    ]

    top_makes = (
        selected["make"]
        .value_counts()
        .head(8)
        .index.tolist()
    )

    top_components = (
        expanded["component"]
        .value_counts()
        .head(8)
        .index.tolist()
    )

    heat = expanded[
        expanded["make"].isin(top_makes)
        & expanded["component"].isin(top_components)
    ]

    heat = (
        heat.groupby(["make", "component"])
        .size()
        .reset_index(name="Complaints")
    )

    if not heat.empty:
        heat_chart = (
            alt.Chart(heat)
            .mark_rect()
            .encode(
                x=alt.X(
                    "component:N",
                    sort=top_components,
                    title=None,
                ),
                y=alt.Y(
                    "make:N",
                    sort=top_makes,
                    title=None,
                ),
                color=alt.Color(
                    "Complaints:Q",
                    title="Count",
                ),
                tooltip=[
                    "make:N",
                    "component:N",
                    alt.Tooltip(
                        "Complaints:Q",
                        format=",",
                    ),
                ],
            )
            .properties(height=350)
        )

        st.altair_chart(
            heat_chart,
            use_container_width=True,
        )

    st.caption(
        "Raw counts reflect the research sample, "
        "not manufacturer reliability or relative risk."
    )

    st.divider()
    st.subheader("Component Co-occurrence")

    pair_counts = Counter()

    for labels in selected["components"]:
        meaningful = sorted(
            set(labels) - {"UNKNOWN OR OTHER"}
        )

        for pair in combinations(meaningful, 2):
            pair_counts[pair] += 1

    pairs = pd.DataFrame(
        [
            {
                "Component Pair": f"{a} + {b}",
                "Complaints": count,
            }
            for (a, b), count
            in pair_counts.most_common(15)
        ]
    )

    if pairs.empty:
        st.info(
            "No component co-occurrence pairs "
            "are present in this selection."
        )
    else:
        st.dataframe(
            pairs,
            hide_index=True,
            use_container_width=True,
        )

    st.info(
        "A complaint can include multiple component "
        "labels. Co-occurrence does not establish "
        "that one component caused another to fail."
    )


def render_explorer():
    st.title("🔎 Complaint Explorer")

    st.write(
        "Browse, filter, and investigate the metadata "
        "of our 70,000 sampled NHTSA complaints."
    )

    df = load_complaints()
    selected = filter_controls(df, "explorer")

    with st.expander("Advanced filters"):
        c1, c2, c3 = st.columns(3)

        with c1:
            only_crashes = st.checkbox(
                "Reported crash only",
                key="explorer_crash",
            )

        with c2:
            only_fires = st.checkbox(
                "Reported fire only",
                key="explorer_fire",
            )

        with c3:
            complaint_search = st.text_input(
                "Complaint ID contains",
                key="explorer_id_search",
            )

        valid_model_years = (
            df["model_year"].dropna()
        )

        min_model_year = int(
            valid_model_years.min()
        )

        max_model_year = int(
            valid_model_years.max()
        )

        model_year_range = st.slider(
            "Vehicle model years",
            min_value=min_model_year,
            max_value=max_model_year,
            value=(min_model_year, max_model_year),
            key="explorer_model_years",
        )

    if only_crashes:
        selected = selected[
            selected["crash_reported_flag"]
        ]

    if only_fires:
        selected = selected[
            selected["fire_reported_flag"]
        ]

    if complaint_search.strip():
        selected = selected[
            selected["complaint_id"]
            .str.contains(
                complaint_search.strip(),
                case=False,
                regex=False,
                na=False,
            )
        ]

    selected = selected[
        selected["model_year"].between(
            model_year_range[0],
            model_year_range[1],
        )
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Matching complaints",
        f"{len(selected):,}",
    )

    c2.metric(
        "Manufacturers",
        f"{selected['make'].nunique():,}",
    )

    c3.metric(
        "Multi-component complaints",
        f"{selected['components'].map(len).gt(1).sum():,}",
    )

    c4.metric(
        "Reported fire flags",
        f"{selected['fire_reported_flag'].sum():,}",
    )

    if selected.empty:
        st.warning("No complaints match your filters.")
        return

    st.divider()
    st.subheader("Complaint Records")

    visible_columns = [
        "complaint_id",
        "received_date",
        "make",
        "model",
        "model_year",
        "component_labels",
        "crash_reported",
        "fire_reported",
    ]

    # Limit rendered rows, not the filtered dataset.
    view = (
        selected
        .sort_values(
            "received_date",
            ascending=False,
        )
        .head(1000)
        .reset_index(drop=True)
    )

    st.caption(
        f"Showing the first {len(view):,} of "
        f"{len(selected):,} matching complaints, "
        "sorted by newest receipt date."
    )

    event = st.dataframe(
        view[visible_columns],
        hide_index=True,
        use_container_width=True,
        height=460,
        key="explorer_results_table",
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "complaint_id":
                st.column_config.TextColumn("Complaint ID"),
            "received_date":
                st.column_config.DatetimeColumn("Received"),
            "make":
                st.column_config.TextColumn("Manufacturer"),
            "model":
                st.column_config.TextColumn("Model"),
            "model_year":
                st.column_config.NumberColumn(
                    "Model Year",
                    format="%d",
                ),
            "component_labels":
                st.column_config.TextColumn(
                    "Component Labels",
                    width="large",
                ),
        },
    )

    selected_rows = event.selection.rows

    if selected_rows:
        row = view.iloc[selected_rows[0]]

        st.subheader("Selected Complaint")

        with st.container(border=True):
            st.markdown(
                f"**Complaint ID:** {row['complaint_id']}"
            )

            st.markdown(
                f"**Vehicle:** "
                f"{row['make']} {row['model']} "
                f"({row['model_year']})"
            )

            st.markdown(
                f"**Components:** "
                f"{row['component_labels']}"
            )

            st.markdown(
                f"**Received:** "
                f"{row['received_date']}"
            )

            st.markdown(
                f"**Crash reported:** "
                f"{bool(row['crash_reported_flag'])}"
            )

            st.markdown(
                f"**Fire reported:** "
                f"{bool(row['fire_reported_flag'])}"
            )

        st.caption(
            "Original narratives are not displayed. "
            "The text requires further privacy review."
        )

    st.divider()

    csv_data = (
        selected[visible_columns]
        .to_csv(index=False)
        .encode("utf-8")
    )

    st.download_button(
        "Download filtered complaint metadata (CSV)",
        data=csv_data,
        file_name="filtered_vehicle_complaints.csv",
        mime="text/csv",
    )

    st.caption(
        "The export contains metadata only, "
        "not raw complaint narratives."
    )
