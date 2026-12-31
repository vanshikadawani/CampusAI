import os
import tempfile
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import re
from rank_bm25 import BM25Okapi

PDF_PATH = "data/document.pdf"
INDEX_DIR = "vector_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:3b"

# Anti-hallucination grounded prompt
QA_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful, accurate document assistant.
Answer the user's question using ONLY the provided document context.

Rules:
1. Do NOT use outside knowledge or guess.
2. If the answer is not clearly present in the context, respond EXACTLY with:
   "I cannot find this information in the provided document."
3. Keep the answer concise, clear, and factual.

Context:
{context}

Question:
{question}

Answer:"""
)


def load_and_split_pdf(pdf_path=PDF_PATH, chunk_size=1000, chunk_overlap=200):
    """Load a PDF, convert page numbers to 1-based indexing, and split into chunks."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = PyMuPDFLoader(pdf_path)
    docs = loader.load()

    # PyMuPDF uses 0-based page numbering (0 = Page 1), so add 1 for accurate citations
    for doc in docs:
        doc.metadata["page"] = doc.metadata.get("page", 0) + 1

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    return docs, chunks


def get_embedding_model(model_name=EMBEDDING_MODEL):
    """Load the local sentence-transformer embedding model on CPU."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},  # Keeps GPU VRAM free for Qwen via Ollama
    )


def build_or_load_vector_store(
    chunks=None,
    index_dir=INDEX_DIR,
    embeddings=None,
    force_rebuild=False,
):
    """Load an existing FAISS index from disk, or build and save a new one."""
    if embeddings is None:
        embeddings = get_embedding_model()

    if os.path.exists(index_dir) and not force_rebuild:
        return FAISS.load_local(
            index_dir,
            embeddings,
            allow_dangerous_deserialization=True,
        )

    if chunks is None:
        raise ValueError("Chunks are required to build a new FAISS index.")

    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(index_dir)
    return vector_store

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "between", "through", "during", "before", "after", "above", "below",
    "and", "or", "but", "if", "then", "so", "than", "that", "this", "these", "those",
    "it", "its", "their", "there", "here", "what", "which", "who", "whom", "whose",
    "where", "when", "why", "how", "all", "any", "each", "every", "both", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own",
    "same", "too", "very", "can", "will", "just", "should", "now", "do", "does",
    "did", "have", "has", "had", "may", "might", "must", "shall", "would", "could",
    "list", "give", "tell", "show", "find", "name", "describe", "explain", "mention",
    "me", "my", "we", "our", "you", "your",
}


def _tokenize(text: str):
    """Lowercase alphanumeric tokenizer with stopword filtering and light plural normalization."""
    tokens = []
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if tok in STOPWORDS:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is", "cs")):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


def build_bm25_index(chunks):
    """Build an in-memory BM25 keyword index from LangChain Document chunks."""
    corpus = [_tokenize(doc.page_content) for doc in chunks]
    return BM25Okapi(corpus)


def hybrid_search(
    query: str,
    vector_store,
    bm25,
    chunks,
    k: int = 8,
    rrf_k: int = 20,
    bm25_weight: float = 2.0,
    faiss_weight: float = 0.5,
    phrase_boost: float = 3.0,
):
    """Combine FAISS dense search and BM25 keyword search using weighted Reciprocal Rank Fusion (RRF)."""
    fetch_n = max(k * 2, 16)

    faiss_hits = vector_store.similarity_search_with_score(query, k=fetch_n)
    q_tokens = _tokenize(query)
    bm25_scores = list(bm25.get_scores(q_tokens))

    # Boost chunks containing exact adjacent query-token bigrams (e.g. "semester iv")
    if phrase_boost > 0 and len(q_tokens) >= 2:
        bigrams = [f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)]
        for i, doc in enumerate(chunks):
            doc_str = " ".join(_tokenize(doc.page_content))
            hits = sum(1 for bg in bigrams if bg in doc_str)
            if hits:
                bm25_scores[i] += phrase_boost * hits

    bm25_top_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:fetch_n]

    doc_map = {}
    rrf_scores = {}

    for rank, (doc, _) in enumerate(faiss_hits, start=1):
        key = (doc.metadata.get("page"), doc.page_content[:200])
        doc_map[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + faiss_weight / (rrf_k + rank)

    for rank, idx in enumerate(bm25_top_idx, start=1):
        doc = chunks[idx]
        key = (doc.metadata.get("page"), doc.page_content[:200])
        doc_map[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + bm25_weight / (rrf_k + rank)

    ranked_keys = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)[:k]
    return [(doc_map[key], rrf_scores[key]) for key in ranked_keys]
    
def get_llm(model_name=LLM_MODEL, temperature=0.0):
    """Connect to the local Qwen model served by Ollama."""
    return ChatOllama(
        model=model_name,
        temperature=temperature,  # 0.0 reduces randomness and hallucinations
    )


def answer_question(question, vector_store, llm, k=4, bm25=None, chunks=None):
    """Retrieve relevant chunks (Hybrid BM25+FAISS or FAISS-only), generate a grounded answer, and return citations."""
    # 1. Retrieve chunks (Hybrid RRF if bm25 & chunks are provided, else FAISS-only)
    if bm25 is not None and chunks is not None:
        results = hybrid_search(question, vector_store, bm25, chunks, k=k)
    else:
        results = vector_store.similarity_search_with_score(question, k=k)

    # 2. Build readable context string with exact page labels
    context_parts = []
    sources = []
    for doc, score in results:
        page_num = doc.metadata.get("page", "?")
        text = doc.page_content.strip()
        context_parts.append(f"[Page {page_num}]\n{text}")
        sources.append(
            {
                "page": page_num,
                "distance": float(score),  # RRF score in Hybrid mode; L2 distance in FAISS-only mode
                "excerpt": text,
            }
        )

    context = "\n\n---\n\n".join(context_parts)

    # 3. Format prompt and invoke LLM via LangChain
    chain = QA_PROMPT | llm
    response = chain.invoke({"context": context, "question": question})

    cited_pages = sorted({s["page"] for s in sources})
    return {
        "answer": response.content.strip(),
        "cited_pages": cited_pages,
        "sources": sources,
    }

#to upload pdf
def build_temp_syllabus_index(pdf_bytes: bytes, embeddings, chunk_size: int = 1500, chunk_overlap: int = 250):
    """Build an in-memory FAISS + BM25 index from uploaded PDF bytes without modifying disk indexes."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        loader = PyMuPDFLoader(tmp_path)
        docs = loader.load()
        # Normalize to 1-indexed page numbers to match your AICTE citations
        for d in docs:
            d.metadata["page"] = d.metadata.get("page", 0) + 1

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)
        if not chunks:
            raise ValueError("No readable text found in the uploaded PDF.")

        temp_vs = FAISS.from_documents(chunks, embeddings)
        temp_bm25 = build_bm25_index(chunks)
        return temp_vs, temp_bm25, chunks
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


COMPARE_PROMPT = ChatPromptTemplate.from_template(
    """You are an academic curriculum comparison assistant.
Compare the two syllabus excerpts below to answer the user's question strictly from the provided text.
Clearly distinguish what is in the **AICTE Model Curriculum** vs the **Uploaded Syllabus**.
If something is not present in one or both documents, say so plainly.

=== AICTE MODEL CURRICULUM ===
{aicte_context}

=== UPLOADED SYLLABUS ===
{user_context}

Question: {question}

Provide a clear, structured answer (use a compact table or bullet list when listing gaps or overlapping courses)."""
)


def compare_syllabi(
    question: str,
    aicte_vs, aicte_bm25, aicte_chunks,
    user_vs, user_bm25, user_chunks,
    llm,
    k: int = 6,
    use_hybrid: bool = True,
):
    """Retrieve from both AICTE and uploaded syllabus PDFs and generate a side-by-side comparison."""
    if use_hybrid:
        aicte_hits = hybrid_search(question, aicte_vs, aicte_bm25, aicte_chunks, k=k)
        user_hits = hybrid_search(question, user_vs, user_bm25, user_chunks, k=k)
    else:
        aicte_hits = aicte_vs.similarity_search_with_score(question, k=k)
        user_hits = user_vs.similarity_search_with_score(question, k=k)

    def _format_hits(hits, label):
        parts, sources = [], []
        for doc, score in hits:
            page = doc.metadata.get("page", "?")
            text = doc.page_content.strip()
            parts.append(f"[{label} — Page {page}]\n{text}")
            sources.append({"page": page, "distance": float(score), "excerpt": text})
        return "\n\n---\n\n".join(parts), sources

    aicte_context, aicte_sources = _format_hits(aicte_hits, "AICTE")
    user_context, user_sources = _format_hits(user_hits, "Uploaded")

    chain = COMPARE_PROMPT | llm
    response = chain.invoke({
        "aicte_context": aicte_context,
        "user_context": user_context,
        "question": question,
    })

    return {
        "answer": response.content.strip(),
        "aicte_pages": sorted({s["page"] for s in aicte_sources}),
        "user_pages": sorted({s["page"] for s in user_sources}),
        "aicte_sources": aicte_sources,
        "user_sources": user_sources,
    }

if __name__ == "__main__":
    embeddings = get_embedding_model()
    vector_store = build_or_load_vector_store(embeddings=embeddings, force_rebuild=False)
    llm = get_llm()

    test_questions = [
        "How is 1 credit defined in terms of lecture, tutorial, and practical hours?",
        "What are the hostel fees at this university?",  # Unanswerable test
    ]

    for q in test_questions:
        print("\n" + "=" * 60)
        print(f"Question: {q}")
        result = answer_question(q, vector_store, llm, k=4)
        print(f"\nAnswer: {result['answer']}")
        print(f"Cited Pages: {result['cited_pages']}")