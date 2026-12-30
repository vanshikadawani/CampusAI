import os
import time
import psutil
import pandas as pd

from rag_pipeline import (
    load_and_split_pdf,
    get_embedding_model,
    build_or_load_vector_store,
    get_llm,
    answer_question,
)

QUESTIONS_PATH = "data/test_questions.csv"
RESULTS_DIR = "results"
REFUSAL_PHRASE = "cannot find this information"


def get_process_ram_mb():
    """Return current Python process RAM usage in megabytes."""
    process = psutil.Process(os.getpid())
    return round(process.memory_info().rss / (1024 * 1024), 2)


def check_citation_hit(expected_page, cited_pages):
    """Check whether the expected 1-based page appears in the retrieved citations."""
    expected_str = str(expected_page).strip()
    if expected_str in ("-", "", "nan"):
        return "N/A"
    try:
        return int(float(expected_str)) in cited_pages
    except ValueError:
        return False


def run_experiment(
    experiment_name,
    chunk_size,
    chunk_overlap,
    index_dir,
    output_csv,
    questions_df,
    embeddings,
    llm,
    k=4,
):
    """Run all 25 test questions for one configuration and save results to CSV."""
    print("\n" + "=" * 65)
    print(f"Running {experiment_name} (chunk_size={chunk_size}, overlap={chunk_overlap}, k={k})")
    print("=" * 65)

    _, chunks = load_and_split_pdf(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Total chunks created: {len(chunks)}")

    vector_store = build_or_load_vector_store(
        chunks=chunks,
        index_dir=index_dir,
        embeddings=embeddings,
        force_rebuild=True,
    )

    records = []
    for _, row in questions_df.iterrows():
        q_id = row["id"]
        q_type = row["type"]
        question = row["question"]
        expected_answer = row["expected_answer"]
        expected_page = row["expected_page"]

        start_time = time.perf_counter()
        result = answer_question(question, vector_store, llm, k=k)
        elapsed_sec = round(time.perf_counter() - start_time, 2)

        ram_mb = get_process_ram_mb()
        model_answer = result["answer"]
        cited_pages = result["cited_pages"]

        refused = REFUSAL_PHRASE in model_answer.lower()
        citation_hit = check_citation_hit(expected_page, cited_pages)

        # Auto-score unanswerable questions; keep Easy/Hard blank for honest manual review
        if q_type == "Unanswerable":
            auto_accurate = 1 if refused else 0
            auto_hallucinated = 0 if refused else 1
        else:
            auto_accurate = ""
            auto_hallucinated = ""

        print(f"  [Q{q_id:02d} | {q_type:12s}] {elapsed_sec:5.2f}s | Citation Hit: {citation_hit} | Refused: {refused}")

        records.append(
            {
                "id": q_id,
                "type": q_type,
                "question": question,
                "expected_answer": expected_answer,
                "expected_page": expected_page,
                "model_answer": model_answer,
                "cited_pages": str(cited_pages),
                "citation_hit": citation_hit,
                "refused": refused,
                "response_time_sec": elapsed_sec,
                "ram_mb": ram_mb,
                "is_accurate": auto_accurate,
                "is_hallucinated": auto_hallucinated,
            }
        )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_df = pd.DataFrame(records)
    results_df.to_csv(output_csv, index=False)

    # Print quick automated summary
    answerable = results_df[results_df["type"] != "Unanswerable"]
    unanswerable = results_df[results_df["type"] == "Unanswerable"]

    avg_time = round(results_df["response_time_sec"].mean(), 2)
    avg_ram = round(results_df["ram_mb"].mean(), 2)
    citation_rate = round((answerable["citation_hit"] == True).mean() * 100, 1)
    refusal_rate = round(unanswerable["refused"].mean() * 100, 1)

    print(f"\nSaved: {output_csv}")
    print(f"  Avg Response Time : {avg_time} s")
    print(f"  Avg Python RAM    : {avg_ram} MB")
    print(f"  Citation Hit Rate : {citation_rate}% (on 20 answerable Qs)")
    print(f"  Refusal Accuracy  : {refusal_rate}% (on 5 unanswerable Qs)")

    return {
        "experiment": experiment_name,
        "chunk_size": chunk_size,
        "total_chunks": len(chunks),
        "avg_response_time_sec": avg_time,
        "avg_ram_mb": avg_ram,
        "citation_hit_rate_pct": citation_rate,
        "unanswerable_refusal_pct": refusal_rate,
    }


if __name__ == "__main__":
    questions_df = pd.read_csv(QUESTIONS_PATH)
    embeddings = get_embedding_model()
    llm = get_llm(temperature=0.0)

    summary = []
    summary.append(
        run_experiment(
            experiment_name="Experiment A (Before)",
            chunk_size=500,
            chunk_overlap=100,
            index_dir="vector_index_exp_a",
            output_csv=os.path.join(RESULTS_DIR, "eval_before.csv"),
            questions_df=questions_df,
            embeddings=embeddings,
            llm=llm,
            k=4,
        )
    )
    summary.append(
        run_experiment(
            experiment_name="Experiment B (After)",
            chunk_size=1000,
            chunk_overlap=100,
            index_dir="vector_index_exp_b",
            output_csv=os.path.join(RESULTS_DIR, "eval_after.csv"),
            questions_df=questions_df,
            embeddings=embeddings,
            llm=llm,
            k=4,
        )
    )

    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(RESULTS_DIR, "experiment_comparison.csv")
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 65)
    print("BEFORE vs AFTER SUMMARY")
    print("=" * 65)
    print(summary_df.to_string(index=False))
    print(f"\nComparison saved to: {summary_path}")