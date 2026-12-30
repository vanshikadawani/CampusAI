import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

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


def get_llm(model_name=LLM_MODEL, temperature=0.0):
    """Connect to the local Qwen model served by Ollama."""
    return ChatOllama(
        model=model_name,
        temperature=temperature,  # 0.0 reduces randomness and hallucinations
    )


def answer_question(question, vector_store, llm, k=4):
    """Retrieve relevant chunks, generate a grounded answer, and return citations."""
    # 1. Semantic search in FAISS
    results = vector_store.similarity_search_with_score(question, k=k)

    # 2. Build readable context string with exact page labels
    context_parts = []
    sources = []
    for doc, distance in results:
        page_num = doc.metadata.get("page", "?")
        text = doc.page_content.strip()
        context_parts.append(f"[Page {page_num}]\n{text}")
        sources.append(
            {
                "page": page_num,
                "distance": float(distance),
                "excerpt": text,
            }
        )

    context = "\n\n---\n\n".join(context_parts)

    # 3. Format prompt and invoke local LLM via LangChain
    chain = QA_PROMPT | llm
    response = chain.invoke({"context": context, "question": question})

    cited_pages = sorted({s["page"] for s in sources})
    return {
        "answer": response.content.strip(),
        "cited_pages": cited_pages,
        "sources": sources,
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