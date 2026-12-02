"""Read the notebook evidence captured for the Research Pipeline tab."""
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import streamlit as st


EVIDENCE = Path(__file__).with_name("research_notebooks.bundle")
CHAPTER_KEY = "pipeline_notebook_number"


def move_to(chapter):
    st.session_state[CHAPTER_KEY] = chapter


def show_tables(tables, notebook, group_number):
    if not tables:
        return
    if len(tables) > 1:
        selected = st.selectbox(
            "Evidence table",
            range(len(tables)),
            format_func=lambda index: tables[index]["title"],
            key=f"notebook_table_{notebook}_{group_number}",
        )
    else:
        selected = 0
        st.markdown(f"**{tables[0]['title']}**")
    table = tables[selected]
    frame = pd.DataFrame(table["rows"], columns=table["cols"])
    st.dataframe(frame, hide_index=True, width="stretch",
                 height=min(350, 38 + 35 * len(frame)))
    st.caption(f"Notebook {notebook:02} · code cell {table['cell']} · saved table")


def render_pipeline():
    st.subheader("Research Pipeline")
    st.write("How did two archives of vehicle complaints become a searchable dashboard? "
             "Follow the notebooks in order, or jump to the question you want to explore.")
    with ZipFile(EVIDENCE) as archive:
        chapters = json.loads(archive.read("chapters.json"))
        number = st.selectbox(
            "Choose a notebook", range(1, len(chapters) + 1),
            format_func=lambda n: f"{n:02} · {chapters[n - 1]['title']}",
            key=CHAPTER_KEY,
        )
        chapter = chapters[number - 1]
        st.caption(f"Notebook {number:02} of {len(chapters):02} · {chapter['source']}")
        st.header(chapter["question"])
        st.write(chapter["intro"])
        for index, group in enumerate(chapter["groups"]):
            st.divider()
            st.subheader(group["heading"])
            st.write(group["body"])
            for figure in group["figures"]:
                st.image(archive.read(figure["path"]),
                         caption=f"{figure['title']} · Notebook {number:02}, code cell {figure['cell']}")
            show_tables(group["tables"], number, index)
    st.divider()
    st.write(chapter["transition"])
    back, forward = st.columns(2)
    if number > 1:
        back.button("← Previous notebook", on_click=move_to, args=(number - 1,),
                    key="previous_research_notebook")
    if number < len(chapters):
        forward.button(f"Next · {chapters[number]['title']} →", on_click=move_to,
                       args=(number + 1,), key="next_research_notebook")


