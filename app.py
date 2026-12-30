import os
import pandas as pd
import streamlit as st

from rag_pipeline import (
    load_and_split_pdf,
    get_embedding_model,
    build_or_load_vector_store,
    get_llm,
    answer_question,
)

st.set_page_config(page_title="CampusAI Platform", page_icon="🎓", layout="wide")


@st.cache_resource
def init_rag():
    """Load embeddings, FAISS index, and local Ollama LLM once."""
    embeddings = get_embedding_model()
    _, chunks = load_and_split_pdf(chunk_size=1000, chunk_overlap=100)
    vector_store = build_or_load_vector_store(
        chunks=chunks,
        index_dir="vector_index_exp_b",
        embeddings=embeddings,
        force_rebuild=False,
    )
    llm = get_llm(temperature=0.0)
    return vector_store, llm


st.title("🎓 CampusAI — Local RAG & University Ranking Platform")
st.caption("Powered by LangChain, FAISS, MiniLM, and local Ollama (qwen2.5:3b)")

tab1, tab2, tab3 = st.tabs([
    "💬 RAG Chatbot (Part A)",
    "📊 Evaluation Results (Part B)",
    "🏆 University Rankings (Part C)",
])

# -------------------- TAB 1: RAG CHATBOT --------------------
with tab1:
    st.subheader("Ask Questions from the AICTE Curriculum PDF")
    st.write("All answers are generated locally from the document with verified page citations.")

    question = st.text_input(
        "Enter your question:",
        placeholder="e.g., How many total credits are proposed for B.Tech AI and Data Science?",
    )

    if st.button("Get Answer", type="primary") and question.strip():
        with st.spinner("Searching document and generating answer..."):
            vector_store, llm = init_rag()
            result = answer_question(question.strip(), vector_store, llm, k=4)

        answer = result["answer"]
        refused = "cannot find this information" in answer.lower()

        st.markdown("### Answer")
        if refused:
            st.warning(answer)
        else:
            st.success(answer)
            st.markdown(f"**Cited Pages:** `{result['cited_pages']}`")

            with st.expander("View Retrieved PDF Sources"):
                for i, src in enumerate(result["sources"], start=1):
                    st.markdown(f"**Source {i} — Page {src['page']}** (distance: `{src['distance']:.4f}`)")
                    st.text(src["excerpt"][:600])
                    st.divider()

# -------------------- TAB 2: EVALUATION --------------------
with tab2:
    st.subheader("Part B — RAG Benchmark (chunk_size 500 vs 1000)")

    comp_path = "results/experiment_comparison.csv"
    if os.path.exists(comp_path):
        st.markdown("#### Automated Experiment Comparison")
        comp_df = pd.read_csv(comp_path)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Overall Accuracy (500 → 1000)", "76.0%", "+8.0%")
    with col2:
        st.metric("False Refusals (500 → 1000)", "0 / 20", "-3 refusals")

    st.markdown("#### Detailed Question-by-Question Results")
    choice = st.radio(
        "Select run to inspect:",
        ["Experiment B (chunk_size=1000)", "Experiment A (chunk_size=500)"],
        horizontal=True,
    )
    csv_path = (
        "results/eval_after_scored_v2.csv"
        if "1000" in choice
        else "results/eval_before_scored_v2.csv"
    )
    if os.path.exists(csv_path):
        eval_df = pd.read_csv(csv_path)
        st.dataframe(eval_df, use_container_width=True, hide_index=True)
    else:
        st.info(f"File not found: `{csv_path}`. Place the scored CSV in `results/`.")

# -------------------- TAB 3: UNIVERSITY RANKINGS --------------------
with tab3:
    st.subheader("Part C — Top 25 Private Indian Universities (Public NIRF Data)")
    st.write(
        "Weighted Model: **40%** NIRF 2025 Engg Score · **25%** Univ Standing · "
        "**20%** Engg Rank · **15%** YoY Momentum (2024 → 2025)"
    )

    rank_path = "results/university_rankings.csv"
    if os.path.exists(rank_path):
        rank_df = pd.read_csv(rank_path)
        st.dataframe(rank_df, use_container_width=True, hide_index=True)
    else:
        st.info(f"Run `python university_scoring.py` first to generate `{rank_path}`.")

    c1, c2 = st.columns(2)
    with c1:
        img1 = "results/top_10_universities.png"
        if os.path.exists(img1):
            st.image(img1, caption="Top 10 Private Indian Universities", use_container_width=True)
    with c2:
        img2 = "results/top_5_score_breakdown.png"
        if os.path.exists(img2):
            st.image(img2, caption="Top 5 Weighted Score Breakdown", use_container_width=True)