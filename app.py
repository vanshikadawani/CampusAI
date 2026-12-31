import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from langchain_groq import ChatGroq

from rag_pipeline import (
    load_and_split_pdf,
    get_embedding_model,
    build_or_load_vector_store,
    build_bm25_index,
    build_temp_syllabus_index,
    compare_syllabi,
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
    """Load embeddings, FAISS index, and BM25 index once."""
    embeddings = get_embedding_model()
    _, chunks = load_and_split_pdf(chunk_size=1500, chunk_overlap=250)
    vector_store = build_or_load_vector_store(
        chunks=chunks,
        index_dir="vector_index_exp_b",
        embeddings=embeddings,
        force_rebuild=False,
    )
    bm25 = build_bm25_index(chunks)
    return vector_store, bm25, chunks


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

    retrieval_mode = st.radio(
        "Retrieval mode:",
        ["Hybrid (BM25 + FAISS)", "Dense Only (FAISS)"],
        index=0,
    )

    st.divider()
    st.subheader("📄 Upload Any PDF (Optional)")
    uploaded_pdf = st.file_uploader(
        "Upload any PDF document",
        type=["pdf"],
        help="Indexed temporarily in memory. Query it directly or compare it with the AICTE curriculum.",
    )

    if uploaded_pdf is not None:
        file_id = f"{uploaded_pdf.name}_{uploaded_pdf.size}"
        if st.session_state.get("uploaded_file_id") != file_id:
            with st.spinner("Indexing your uploaded PDF..."):
                emb = get_embedding_model()
                u_vs, u_bm25, u_chunks = build_temp_syllabus_index(
                    uploaded_pdf.getvalue(),
                    embeddings=emb,
                    chunk_size=1500,
                    chunk_overlap=250,
                )
                st.session_state["uploaded_file_id"] = file_id
                st.session_state["user_index"] = (u_vs, u_bm25, u_chunks)
                st.session_state["user_pdf_name"] = uploaded_pdf.name
        st.success(f"Loaded: `{uploaded_pdf.name}`")
    else:
        st.session_state.pop("uploaded_file_id", None)
        st.session_state.pop("user_index", None)
        st.session_state.pop("user_pdf_name", None)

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
    has_upload = "user_index" in st.session_state

    if has_upload:
        st.subheader("Ask Questions or Compare PDFs")
        st.write("All answers are generated from the selected document(s) with verified page citations.")
        query_mode = st.radio(
            "Query mode:",
            [
                "Compare Both (AICTE vs Uploaded)",
                "Uploaded PDF Only",
                "AICTE Curriculum Only",
            ],
            horizontal=True,
        )
    else:
        st.subheader("Ask Questions from Your Documents")
        st.info(
            "No PDF uploaded — answers will be generated **by default from the AICTE Curriculum PDF**. "
            "Upload any PDF from the sidebar to query it directly or compare it with the AICTE curriculum."
        )
        query_mode = "AICTE Curriculum Only"

    placeholder = (
        "e.g., Which core AI subjects from the AICTE model are missing in my syllabus?"
        if query_mode == "Compare Both (AICTE vs Uploaded)"
        else "e.g., How many total credits are proposed for B.Tech AI and Data Science?"
    )
    question = st.text_input("Enter your question:", placeholder=placeholder)

    if st.button("Get Answer", type="primary") and question.strip():
        use_hybrid = "Hybrid" in retrieval_mode
        score_label = "RRF score" if use_hybrid else "distance"

        with st.spinner("Searching document(s) and generating answer..."):
            llm = load_llm(backend, groq_key)

            if query_mode == "Compare Both (AICTE vs Uploaded)":
                aicte_vs, aicte_bm25, aicte_chunks = init_vector_store()
                user_vs, user_bm25, user_chunks = st.session_state["user_index"]
                result = compare_syllabi(
                    question.strip(),
                    aicte_vs, aicte_bm25, aicte_chunks,
                    user_vs, user_bm25, user_chunks,
                    llm,
                    k=min(top_k, 8),
                    use_hybrid=use_hybrid,
                )
            elif query_mode == "Uploaded PDF Only":
                user_vs, user_bm25, user_chunks = st.session_state["user_index"]
                result = answer_question(
                    question.strip(),
                    user_vs,
                    llm,
                    k=top_k,
                    bm25=user_bm25 if use_hybrid else None,
                    chunks=user_chunks if use_hybrid else None,
                )
            else:
                aicte_vs, aicte_bm25, aicte_chunks = init_vector_store()
                result = answer_question(
                    question.strip(),
                    aicte_vs,
                    llm,
                    k=top_k,
                    bm25=aicte_bm25 if use_hybrid else None,
                    chunks=aicte_chunks if use_hybrid else None,
                )

        st.markdown("### Answer")
        if query_mode == "Compare Both (AICTE vs Uploaded)":
            st.success(result["answer"])
            st.markdown(
                f"**AICTE Pages:** `{result['aicte_pages']}` &nbsp;|&nbsp; "
                f"**{st.session_state['user_pdf_name']} Pages:** `{result['user_pages']}`"
            )
            c1, c2 = st.columns(2)
            with c1:
                with st.expander("View AICTE PDF Sources"):
                    for i, src in enumerate(result["aicte_sources"], start=1):
                        st.markdown(
                            f"**Source {i} — Page {src['page']}** ({score_label}: `{src['distance']:.4f}`)"
                        )
                        st.text(src["excerpt"][:500])
                        st.divider()
            with c2:
                with st.expander(f"View {st.session_state['user_pdf_name']} Sources"):
                    for i, src in enumerate(result["user_sources"], start=1):
                        st.markdown(
                            f"**Source {i} — Page {src['page']}** ({score_label}: `{src['distance']:.4f}`)"
                        )
                        st.text(src["excerpt"][:500])
                        st.divider()
        else:
            answer = result["answer"]
            refused = "cannot find this information" in answer.lower()
            if refused:
                st.warning(answer)
            else:
                st.success(answer)
                st.markdown(f"**Cited Pages:** `{result['cited_pages']}`")
                with st.expander("View Retrieved PDF Sources"):
                    for i, src in enumerate(result["sources"], start=1):
                        st.markdown(
                            f"**Source {i} — Page {src['page']}** ({score_label}: `{src['distance']:.4f}`)"
                        )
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
            st.caption(
                "Effective weights: "
                f"**Engg Score** `{norm_weights['f1_engg_score']*100:.1f}%` · "
                f"**Univ Standing** `{norm_weights['f2_univ_score']*100:.1f}%` · "
                f"**Engg Rank** `{norm_weights['f3_rank_score']*100:.1f}%` · "
                f"**YoY Momentum** `{norm_weights['f4_momentum_score']*100:.1f}%`"
            )

            # Recompute live composite score & rank
            live_df = base_df.copy()
            live_df["live_score"] = sum(
                live_df[col] * w for col, w in norm_weights.items()
            ).round(2)
            live_df = live_df.sort_values("live_score", ascending=False).reset_index(drop=True)
            live_df["live_rank"] = live_df.index + 1

            # Track movement vs default ranking (40/25/20/15)
            if "final_rank" in live_df.columns:
                live_df["rank_change"] = live_df["final_rank"] - live_df["live_rank"]
            else:
                live_df["rank_change"] = 0

            # Live KPI highlight for Top #1 and Biggest Mover
            top1 = live_df.iloc[0]
            mover = live_df.sort_values("rank_change", ascending=False).iloc[0]
            m1, m2, m3 = st.columns(3)
            m1.metric("Current #1 University", top1["university"], f"{top1['live_score']:.2f} / 100")
            m2.metric(
                "Biggest Climber vs Default",
                mover["university"] if mover["rank_change"] > 0 else "No Change",
                f"+{int(mover['rank_change'])} ranks" if mover["rank_change"] > 0 else "0",
            )
            m3.metric("Total Slider Sum", f"{total_w}%", "Auto-normalized" if total_w != 100 else "Exact 100%")

            # Live Charts
            c1, c2 = st.columns(2)

            with c1:
                top10 = live_df.head(10).sort_values("live_score", ascending=True)
                fig1, ax1 = plt.subplots(figsize=(7.5, 4.5))
                bars = ax1.barh(top10["university"].str.slice(0, 32), top10["live_score"], color="#2b6cb0")
                for bar in bars:
                    width = bar.get_width()
                    ax1.text(width + 1, bar.get_y() + bar.get_height() / 2, f"{width:.2f}", va="center", fontsize=8)
                ax1.set_xlim(0, 100)
                ax1.set_xlabel("Composite Score (out of 100)")
                ax1.set_title("Top 10 Universities (Live)", fontsize=11, fontweight="bold")
                ax1.grid(axis="x", linestyle="--", alpha=0.5)
                plt.tight_layout()
                st.pyplot(fig1)
                plt.close(fig1)

            with c2:
                top5 = live_df.head(5).copy()
                contrib = pd.DataFrame(
                    {
                        f"{feature_cols[col]} ({norm_weights[col]*100:.0f}%)": (top5[col] * w).values
                        for col, w in norm_weights.items()
                    },
                    index=top5["university"].str.slice(0, 30),
                )
                fig2, ax2 = plt.subplots(figsize=(8.0, 4.5))
                contrib.plot(kind="barh", stacked=True, ax=ax2, colormap="tab20c")
                ax2.invert_yaxis()
                ax2.set_xlim(0, 100)
                ax2.set_xlabel("Weighted Points (out of 100)")
                ax2.set_title("Top 5 Weighted Score Breakdown (Live)", fontsize=11, fontweight="bold")
                ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
                ax2.grid(axis="x", linestyle="--", alpha=0.5)
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)

            # Live ranked table
            st.markdown("#### Full Ranked Table (Live)")
            display_cols = [
                c for c in [
                    "live_rank", "rank_change", "university", "city",
                    "live_score", "nirf_engg_rank_2025", "nirf_engg_score_2025",
                    "nirf_univ_rank_2025", "yoy_delta",
                ]
                if c in live_df.columns
            ]

            if st.checkbox("Show normalized scoring features (f1–f4) & default score"):
                display_cols += [
                    c for c in [
                        "composite_score", "f1_engg_score", "f2_univ_score",
                        "f3_rank_score", "f4_momentum_score",
                    ]
                    if c in live_df.columns
                ]

            st.dataframe(live_df[display_cols], use_container_width=True, hide_index=True)