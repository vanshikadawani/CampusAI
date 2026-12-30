import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from langchain_groq import ChatGroq

from rag_pipeline import (
    load_and_split_pdf,
    get_embedding_model,
    build_or_load_vector_store,
    get_llm,
    answer_question,
)

st.set_page_config(page_title="CampusAI Platform", page_icon="🎓", layout="wide")


def get_groq_api_key():
    """Read Groq API key from Streamlit secrets (Cloud) or env var (Local)."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


@st.cache_resource
def init_vector_store():
    """Load embeddings and FAISS index once (builds automatically on Cloud)."""
    embeddings = get_embedding_model()
    _, chunks = load_and_split_pdf(chunk_size=1000, chunk_overlap=100)
    return build_or_load_vector_store(
        chunks=chunks,
        index_dir="vector_index_exp_b",
        embeddings=embeddings,
        force_rebuild=False,
    )


def load_llm(backend: str, groq_key: str):
    """Return either Cloud Groq LLM or Local Ollama LLM."""
    if backend == "Cloud (Groq — openai/gpt-oss-120b)":
        if not groq_key:
            st.error("Add `GROQ_API_KEY` in Streamlit Secrets (or sidebar) to use Cloud mode.")
            st.stop()
        return ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.0,
            groq_api_key=groq_key,
        )
    return get_llm(temperature=0.0)


# -------------------- SIDEBAR: BACKEND SWITCH --------------------
with st.sidebar:
    st.header("⚙️ LLM Backend")
    default_key = get_groq_api_key()
    default_index = 0 if default_key else 1
    backend = st.radio(
        "Select inference mode:",
        [
            "Cloud (Groq — openai/gpt-oss-120b)",
            "Local (Ollama — qwen2.5:3b)",
        ],
        index=default_index,
    )

    if "Groq" in backend and not default_key:
        groq_key = st.text_input("Groq API Key", type="password")
    else:
        groq_key = default_key

    top_k = st.slider("Chunks to retrieve (k)", min_value=2, max_value=12, value=8, step=1)

    st.caption("Powered by LangChain, FAISS, MiniLM, and Ollama (`qwen2.5:3b`) / Groq (`openai/gpt-oss-120b`)")


st.title("🎓 CampusAI — Local RAG & University Ranking Platform")
st.caption("Powered by LangChain, FAISS, MiniLM, and Ollama (`qwen2.5:3b`) / Groq (`openai/gpt-oss-120b`)")

tab1, tab2, tab3 = st.tabs([
    "💬 RAG Chatbot (Part A)",
    "📊 Evaluation Results (Part B)",
    "🏆 University Rankings (Part C)",
])

# -------------------- TAB 1: RAG CHATBOT --------------------
with tab1:
    st.subheader("Ask Questions from the AICTE Curriculum PDF")
    st.write("All answers are generated from the document with verified page citations.")

    question = st.text_input(
        "Enter your question:",
        placeholder="e.g., How many total credits are proposed for B.Tech AI and Data Science?",
    )

    if st.button("Get Answer", type="primary") and question.strip():
        with st.spinner("Searching document and generating answer..."):
            vector_store = init_vector_store()
            llm = load_llm(backend, groq_key)
            result = answer_question(question.strip(), vector_store, llm, k=top_k)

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
    st.subheader("Part C — Top 25 Private Indian Universities (Interactive NIRF Model)")
    st.write(
        "Drag the sliders below to test **what-if weightings** live. "
        "Scores automatically normalize so weights always sum to 100%."
    )

    rank_path = "results/university_rankings.csv"
    if not os.path.exists(rank_path):
        st.info(f"Run `python university_scoring.py` first to generate `{rank_path}`.")
    else:
        base_df = pd.read_csv(rank_path).copy()

        # Feature definitions
        feature_cols = {
            "f1_engg_score": "Engg Score 2025",
            "f2_univ_score": "Univ Standing 2025",
            "f3_rank_score": "Engg Rank 2025",
            "f4_momentum_score": "YoY Momentum",
        }
        for col in feature_cols:
            base_df[col] = pd.to_numeric(base_df[col], errors="coerce").fillna(0.0)

        # Interactive sliders
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            w1 = st.slider("Engg Score 2025", 0, 100, 40, step=5)
        with s2:
            w2 = st.slider("Univ Standing 2025", 0, 100, 25, step=5)
        with s3:
            w3 = st.slider("Engg Rank 2025", 0, 100, 20, step=5)
        with s4:
            w4 = st.slider("YoY Momentum", 0, 100, 15, step=5)

        raw_weights = {
            "f1_engg_score": w1,
            "f2_univ_score": w2,
            "f3_rank_score": w3,
            "f4_momentum_score": w4,
        }
        total_w = sum(raw_weights.values())

        if total_w == 0:
            st.warning("All sliders are at 0 — move at least one slider to compute rankings.")
        else:
            norm_weights = {k: v / total_w for k, v in raw_weights.items()}

            # Show effective normalized weights
            st.caption