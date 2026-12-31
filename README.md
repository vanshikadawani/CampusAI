# CampusAI — Hybrid RAG & University Ranking Platform

**Live Demo:** [https://vanshikadawani-campusai-app-ibutrs.streamlit.app/](https://vanshikadawani-campusai-app-ibutrs.streamlit.app/)

An AI-enabled campus assessment platform combining a **dual-backend Retrieval-Augmented Generation (RAG)** chatbot with **Hybrid Search (BM25 + FAISS + RRF)**, **custom PDF upload & side-by-side syllabus comparison**, a controlled **before/after evaluation benchmark**, and an **interactive public-data university ranking dashboard** — unified in a **Streamlit** web app.

## Architecture

```mermaid
flowchart LR
    A[AICTE PDF / Uploaded PDF] --> B[PyMuPDFLoader & Chunker<br/>1500 / 250 overlap]
    B --> C[FAISS Dense Index<br/>all-MiniLM-L6-v2]
    B --> D[BM25 Keyword Index<br/>Stopwords + Bigram Boost]
    C --> E[Weighted RRF Fusion]
    D --> E
    E --> F[LLM Backend<br/>Groq openai/gpt-oss-120b / Ollama qwen2.5:3b]
    F --> G[Grounded Answer +<br/>Verified Page Citations]
```

## Key Features
- **Dual-Backend Inference:** Switch live between **Cloud (`openai/gpt-oss-120b` via Groq)** and **Local (`qwen2.5:3b` via Ollama)** from the sidebar. Automatically defaults to Cloud when `GROQ_API_KEY` is configured in Streamlit Secrets or environment variables.
- **Hybrid Search (`BM25 + FAISS`) with Weighted RRF:** Combines dense semantic search (`FAISS`) and lexical keyword search (`rank-bm25`) using weighted Reciprocal Rank Fusion (`rrf_k=20`, stopword filtering, light plural normalization, and bigram phrase boosting). Toggle live between **Hybrid** and **Dense Only**, and tune `k` (`2–12`, default `8`).
- **Custom PDF Upload & Comparison Mode:** Upload any readable PDF in the sidebar to index it temporarily in memory without modifying disk indexes.
  - **No PDF uploaded:** Queries the default **AICTE Model Curriculum PDF** with a clear status banner.
  - **PDF uploaded:** Unlocks 3 modes — **Compare Both (AICTE vs Uploaded)**, **Uploaded PDF Only** (works with any readable PDF), and **AICTE Curriculum Only**.
- **Interactive Evaluation & Rankings:** Inspect the 25-question A/B benchmark in Tab 2 and explore live, auto-normalized NIRF weighting sliders with rank-movement KPIs and Matplotlib charts in Tab 3.

## Tech Stack
- **RAG & LLMs:** LangChain, Groq (`openai/gpt-oss-120b`), Ollama (`qwen2.5:3b`), FAISS, `rank-bm25`, HuggingFace Embeddings (`all-MiniLM-L6-v2`), PyMuPDFLoader
- **Evaluation & Telemetry:** Pandas, `psutil` (Python process RAM), `time.perf_counter()`
- **Data & Visualization:** Pandas, Matplotlib, Seaborn
- **Web App & Deployment:** Streamlit, Streamlit Community Cloud

## Project Structure
```text
campusAI/
├── app.py                              # Unified 3-tab Streamlit dashboard
├── rag_pipeline.py                     # Hybrid RAG, temp PDF indexing & comparison pipeline
├── evaluate.py                         # Part B: 25-question A/B benchmark script
├── university_scoring.py               # Part C: Public-data scoring & charts
├── data/
│   ├── document.pdf                    # AICTE B.Tech AI & DS curriculum PDF
│   ├── test_questions.csv              # 25 curated Qs (10 Easy, 10 Hard, 5 Unanswerable)
│   └── universities.csv                # 25 private Indian universities (NIRF 2024/2025)
├── vector_index_exp_b/                 # Active production FAISS index (chunk_size=1500/250)
└── results/
    ├── eval_before_scored_v2.csv       # Experiment A (chunk_size=500) scored results
    ├── eval_after_scored_v2.csv        # Experiment B (chunk_size=1000) scored results
    ├── experiment_comparison.csv       # Automated summary comparison
    ├── university_rankings.csv         # Final ranked 25-university table
    ├── top_10_universities.png         # Top 10 horizontal bar chart
    └── top_5_score_breakdown.png       # Top 5 stacked weighted breakdown chart
```

## Setup & How to Run Locally

### 1. Prerequisites
- **Option A — Local Inference (Ollama):** Install Ollama and pull `qwen2.5:3b` (no cloud account required):
  ```powershell
  ollama pull qwen2.5:3b
  ollama list
  ```
- **Option B — Cloud Inference (Groq):** Set your API key as an environment variable (or enter it in the sidebar):
  ```powershell
  $env:GROQ_API_KEY="your_groq_api_key_here"
  ```
- **Conda environment** (`campusai`, Python 3.11) activated.

### 2. Run Individual Modules
```powershell
# Part A: Quick RAG smoke test
python rag_pipeline.py

# Part B: Run 25-question benchmark (chunk_size 500 vs 1000)
python evaluate.py

# Part C: Compute university rankings and generate charts
python university_scoring.py
```

### 3. Launch the Streamlit Dashboard
```powershell
streamlit run app.py
```
Open `http://localhost:8501` in your browser to explore:
- **Tab 1 — RAG Chatbot (Part A):** Ask questions from the default AICTE PDF, upload any custom PDF to query it directly, or run side-by-side syllabus comparisons with verified page citations and expandable source excerpts.
- **Tab 2 — Evaluation Results (Part B):** Compare Experiment A vs Experiment B metrics and inspect all 25 rows.
- **Tab 3 — University Rankings (Part C):** Drag interactive weighting sliders (`0–100%`, auto-normalized) to test what-if rankings and live charts across 25 private Indian universities.

---

## Part B — Evaluation Results (25 Questions)

Only one variable (`chunk_size`) was changed between benchmark runs (`chunk_overlap=100`, `k=4`, `temperature=0.0` held constant):

| Metric | Experiment A (`chunk_size=500`) | Experiment B (`chunk_size=1000`) |
| :--- | :---: | :---: |
| **Total Chunks** | 730 | 367 |
| **Overall Accuracy** | 17/25 (68.0%) | **19/25 (76.0%)** |
| **Easy (10 Qs)** | 7/10 (70.0%) | **8/10 (80.0%)** |
| **Hard (10 Qs)** | 5/10 (50.0%) | **6/10 (60.0%)** |
| **Unanswerable Refusal (5 Qs)** | **5/5 (100.0%)** | **5/5 (100.0%)** |
| **Hallucinations** | 2/25 (8.0%) | 2/25 (8.0%) |
| **Citation Hit Rate (20 Qs)** | **17/20 (85.0%)** | 16/20 (80.0%) |
| **False Refusals (on Answerable Qs)** | 3/20 | **0/20** |
| **Avg Response Time** | 0.98 s *(Q01 = 9.90 s cold start)* | **0.77 s** |
| **Avg Python Process RAM** | 676.87 MB | 697.32 MB |

### Key Takeaways & Post-Benchmark Upgrades
- **Benchmark Wins (500 → 1000):** Fixed Q04 (`54` Program Core credits), Q12 (all 3 mandatory visit/workshop/lecture items), and Q15 (all 5 EEC courses instead of 2).
- **Production Upgrade (`chunk_size=1500, chunk_overlap=250` + Hybrid Search):** Added after benchmark testing to prevent multi-column semester tables (e.g., Semester IV, all 8 subjects) from splitting across chunk boundaries and to boost exact keyword matches like course codes and semester labels.
- **Model Capacity Note:** Smaller local models (`qwen2.5:3b`) occasionally omit trailing rows in dense PDF tables; switching to **Cloud (`openai/gpt-oss-120b`)** parses full tables reliably.

### Notable Failure Cases (Benchmark Runs)
1. **Q16 (Multi-page credit comparison):** Both runs missed summary pages 25 & 27 and pulled individual 3-credit subject chunks, returning wrong semester totals (`3 vs 3` / `3 vs 6` instead of `27.5 vs 17`).
2. **Q09 (Semester VI total credits):** Dense retrieval missed page 27, causing a refusal in Experiment A and a wrong value (`6` instead of `17`) in Experiment B.
3. **Q17 (Nine SIP modules):** The module list spans pages 149–151; Experiment A refused and Experiment B returned only Modules 4–7.

---

## Part C — University Ranking Methodology (Public Data)

All scores are derived strictly from published **NIRF 2024 & 2025 Engineering** and **NIRF 2025 University** rankings (no fabricated or subjective estimates):

- **40% — NIRF 2025 Engineering Score (`f1_engg_score`):** Published score out of 100.
- **25% — NIRF 2025 University Standing (`f2_univ_score`):** `101 − University Rank` (or `0` if unranked in Top 100).
- **20% — Inverse Engineering Rank (`f3_rank_score`):** `101 − Engineering Rank`.
- **15% — YoY Momentum (`f4_momentum_score`):** Min-max normalized score change (`2024 → 2025`).

### Top 5 Private Indian Universities (Default 40/25/20/15 Weights)
| Rank | University | City | Composite Score |
| :---: | :--- | :--- | :---: |
| 1 | BITS Pilani | Pilani | **83.22** |
| 2 | SRMIST | Chennai | **71.24** |
| 3 | Amrita Vishwa Vidyapeetham | Coimbatore | **70.93** |
| 4 | Siksha 'O' Anusandhan (SOA) | Bhubaneswar | **70.65** |
| 5 | Saveetha Institute of Medical & Technical Sciences | Chennai | **69.96** |

## Visualizations
- **Top 10 Universities:** `results/top_10_universities.png`
- **Top 5 Weighted Breakdown:** `results/top_5_score_breakdown.png`

## Limitations & Transparency
- **RAM Measurement:** `psutil` reports Python process RAM only; Ollama serves `qwen2.5:3b` in a separate background process using GPU VRAM (~1.9 GB model size).
- **Uploaded PDF Text Requirement:** Scanned image-only PDFs without embedded selectable text cannot be parsed without OCR (`PyMuPDFLoader`).
- **Comparison Mode Scope:** `Compare Both (AICTE vs Uploaded)` is specialized for academic syllabi/curricula; `Uploaded PDF Only` works for any readable PDF.
- **NIRF Coverage:** Institutions without a published NIRF 2025 Engineering score (such as IIIT Hyderabad) are excluded from the 25-university table to keep all comparisons apples-to-apples.
- **Imputation:** Symbiosis International had no published 2024 Engineering score in the source table, so its YoY delta was imputed using the peer-group median (`+0.96`).
- **Minor Label Drift:** In Experiment B, Q12 swapped bullet labels `b`/`c` relative to the PDF while keeping all three facts intact, and Q15 dropped `- I` / `- II` suffixes from four EEC course titles.