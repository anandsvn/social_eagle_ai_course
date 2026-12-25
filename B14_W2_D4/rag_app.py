# --- 1. Standard Library & Third-Party Imports ---
from collections import Counter
import html
import math
import os
from pathlib import Path
import re
import tempfile
import streamlit as st
from ddgs import DDGS
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --- 2. Environment Variable Loading (.env) ---
def load_env_file() -> None:
    """Load key=value pairs from a .env file in the current or parent directory."""
    app_dir = Path(__file__).resolve().parent
    for env_path in (app_dir / ".env", app_dir.parent / ".env"):
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
        break


load_env_file()

# --- 3. Streamlit Page Configuration & Animated Workbench Styling ---
st.set_page_config(
    page_title="Multi-PDF RAG Workbench",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1300px;
    }

    /* Keyframe Animations */
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseDot {
        0%, 100% { transform: scale(1); opacity: 1; box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.55); }
        50% { transform: scale(1.18); opacity: 0.85; box-shadow: 0 0 0 7px rgba(52, 211, 153, 0); }
    }
    @keyframes shimmerFlow {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes barGrow {
        from { width: 0%; }
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #090d16 0%, #0f172a 55%, #111827 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.22);
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0;
    }
    .sidebar-brand {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.18), rgba(56, 189, 248, 0.12));
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 14px;
        padding: 0.9rem 1rem;
        margin-bottom: 1rem;
        animation: fadeSlideUp 0.45s ease-out;
    }
    .sidebar-brand-title {
        font-weight: 700;
        font-size: 1.02rem;
        color: #f8fafc;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    .sidebar-brand-sub {
        font-size: 0.76rem;
        color: #94a3b8;
        margin: 0.25rem 0 0 0;
    }
    .sidebar-section-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #38bdf8;
        margin-bottom: 0.35rem;
    }

    /* Top Animated Workbench Header */
    .workbench-header {
        background: linear-gradient(125deg, #090d16, #111827, #1e1b4b, #0f172a);
        background-size: 240% 240%;
        animation: shimmerFlow 12s ease infinite, fadeSlideUp 0.45s ease-out;
        border: 1px solid rgba(99, 102, 241, 0.34);
        border-radius: 16px;
        padding: 1.45rem 1.85rem;
        margin-bottom: 1.15rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        box-shadow: 0 16px 36px rgba(2, 6, 23, 0.32);
    }
    .workbench-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #38bdf8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.3);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }
    .workbench-title {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: -0.025em;
    }
    .workbench-subtitle {
        margin: 0.3rem 0 0 0;
        font-size: 0.93rem;
        color: #94a3b8;
    }
    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.45rem 0.9rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .status-ready {
        color: #34d399;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #34d399;
        animation: pulseDot 2s infinite;
    }
    .status-idle {
        color: #fbbf24;
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.35);
    }

    /* Visual Pipeline Diagram */
    .pipeline-flow {
        display: grid;
        grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr;
        align-items: center;
        gap: 0.55rem;
        background: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 0.85rem 1.15rem;
        margin-bottom: 1.15rem;
        animation: fadeSlideUp 0.55s ease-out;
    }
    .pipe-node {
        background: rgba(30, 41, 59, 0.75);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 10px;
        padding: 0.55rem 0.75rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .pipe-node:hover {
        transform: translateY(-2px);
        border-color: #38bdf8;
    }
    .pipe-step {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        color: #38bdf8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .pipe-name {
        font-size: 0.84rem;
        font-weight: 600;
        color: #f8fafc;
        margin-top: 0.12rem;
    }
    .pipe-arrow {
        color: #6366f1;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
    }

    /* Styled File Uploader */
    div[data-testid="stFileUploader"] {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.04) 0%, rgba(99, 102, 241, 0.05) 100%);
        border: 1px solid rgba(99, 102, 241, 0.24);
        border-radius: 14px;
        padding: 0.85rem 1rem 1rem 1rem;
        animation: fadeSlideUp 0.5s ease-out;
    }
    div[data-testid="stFileUploader"] > section {
        border: 2px dashed rgba(99, 102, 241, 0.55);
        border-radius: 12px;
        background: rgba(99, 102, 241, 0.04);
        padding: 1.35rem;
        transition: all 0.25s ease;
    }
    div[data-testid="stFileUploader"] > section:hover {
        border-color: #38bdf8;
        background: rgba(56, 189, 248, 0.08);
        box-shadow: 0 0 24px rgba(56, 189, 248, 0.12);
    }
    div[data-testid="stFileUploader"] button {
        background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%);
        color: #ffffff;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.2rem;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.35);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    div[data-testid="stFileUploader"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.45);
        color: #ffffff;
    }

    /* Telemetry KPI Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 1rem 0 1.25rem 0;
    }
    .kpi-card {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.9) 0%, rgba(15, 23, 42, 0.98) 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-top: 3px solid #6366f1;
        border-radius: 13px;
        padding: 1rem 1.15rem;
        box-shadow: 0 8px 20px rgba(2, 6, 23, 0.14);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        animation: fadeSlideUp 0.55s ease-out;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(2, 6, 23, 0.24);
    }
    .kpi-label {
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #94a3b8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.5rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 0.28rem;
    }

    /* Q&A Response Cards */
    .question-bubble {
        background: rgba(99, 102, 241, 0.09);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.6rem;
        font-weight: 500;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        animation: fadeSlideUp 0.35s ease-out;
    }
    .mode-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        color: #c4b5fd;
        background: rgba(139, 92, 246, 0.16);
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        white-space: nowrap;
    }
    .answer-panel {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.92) 0%, rgba(15, 23, 42, 0.98) 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-left: 4px solid #38bdf8;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        color: #e2e8f0;
        line-height: 1.65;
        margin-bottom: 0.65rem;
        box-shadow: 0 8px 22px rgba(2, 6, 23, 0.16);
        animation: fadeSlideUp 0.45s ease-out;
    }
    .source-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 500;
        color: #38bdf8;
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 999px;
        padding: 0.24rem 0.75rem;
        margin: 0.2rem 0.35rem 0.2rem 0;
        transition: transform 0.15s ease, background 0.15s ease;
    }
    .source-chip:hover {
        transform: translateY(-1px);
        background: rgba(56, 189, 248, 0.18);
    }

    /* Graphical Metadata & Chunk Bars */
    .meta-card {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.9) 0%, rgba(15, 23, 42, 0.98) 100%);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 13px;
        padding: 1rem 1.15rem;
        color: #e2e8f0;
        margin-bottom: 0.8rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
        animation: fadeSlideUp 0.45s ease-out;
    }
    .meta-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.45);
    }
    .meta-card-title {
        font-weight: 600;
        font-size: 0.96rem;
        color: #f8fafc;
        margin-bottom: 0.45rem;
    }
    .meta-kv {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #94a3b8;
        line-height: 1.65;
    }
    .bar-track {
        width: 100%;
        height: 8px;
        background: rgba(148, 163, 184, 0.14);
        border-radius: 999px;
        overflow: hidden;
        margin-top: 0.55rem;
    }
    .bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #6366f1 0%, #38bdf8 100%);
        animation: barGrow 0.75s ease-out;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- 4. API Key Validation ---
if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY environment variable is not set. Add it to .env or export it before running.")
    st.stop()

# --- 5. Prompts for Grounded RAG & Advanced RAG Strategies ---
RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant answering questions strictly from the provided PDF excerpts. "
            "Each excerpt includes its source file name and page number. "
            "If different documents disagree or give conflicting information, explicitly state the "
            "disagreement and cite what each document says rather than quietly picking one. "
            "If the provided excerpts do not contain the answer, say so clearly.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}",
        ),
    ]
)

SELF_RAG_CRITIQUE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict fact-checking verifier for a RAG system. Compare the Draft Answer against "
            "the Context excerpts. Check whether every claim is directly supported, whether any part of "
            "the question is unanswered by the excerpts, and whether any conflicting documents were missed.\n"
            "Return your response in this exact format:\n"
            "VERDICT: <SUPPORTED | PARTIALLY SUPPORTED | INSUFFICIENT CONTEXT>\n"
            "CRITIQUE: <1-2 sentences on what was verified or unsupported>\n"
            "FINAL_ANSWER: <The verified, corrected final answer strictly grounded in the excerpts>",
        ),
        (
            "human",
            "Question: {question}\n\nContext:\n{context}\n\nDraft Answer:\n{draft}",
        ),
    ]
)

CRAG_GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a retrieval relevance grader. Given a user question and a document excerpt, "
            "reply with ONLY 'RELEVANT' if the excerpt contains information useful for answering the "
            "question, or 'IRRELEVANT' if it does not.",
        ),
        (
            "human",
            "Question: {question}\n\nExcerpt:\n{excerpt}",
        ),
    ]
)

CRAG_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's question into a concise, keyword-rich search query to improve "
            "document retrieval. Return ONLY the rewritten query.",
        ),
        (
            "human",
            "{question}",
        ),
    ]
)

FUSION_QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Generate 3 diverse search query variations (using synonyms and alternative phrasing) "
            "for the user's question to improve multi-document retrieval. Return one query per line, "
            "with no numbering or bullets.",
        ),
        (
            "human",
            "{question}",
        ),
    ]
)

RERANK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Score how directly relevant the excerpt is to answering the question on a scale from 0 to 10 "
            "(10 = exact answer/code match, 0 = completely unrelated). Return ONLY a single integer.",
        ),
        (
            "human",
            "Question: {question}\n\nExcerpt:\n{excerpt}",
        ),
    ]
)

RAG_MODE_DESCRIPTIONS = {
    "Standard RAG": "Single-pass FAISS similarity search + grounded answer.",
    "Self-RAG": "Drafts an answer, then self-critiques and verifies every claim against the chunks.",
    "Corrective RAG (CRAG)": "Grades retrieved chunks for relevance; rewrites & re-searches if chunks are weak.",
    "Fusion RAG": "Generates multiple query variations and merges results with Reciprocal Rank Fusion (RRF).",
    "BM25 Rerank": "Finds candidates via BM25 keyword matching + FAISS, then reranks best chunks to the top.",
}

# --- 6. Sidebar Configuration Controls (Strategy, Chunking, Retrieval, LLM, Workspace) ---
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">⚙️ RAG Control Center</div>
            <div class="sidebar-brand-sub">Switch RAG strategies &amp; tune parameters live</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown('<div class="sidebar-section-label">01 · RAG Strategy</div>', unsafe_allow_html=True)
        rag_mode = st.selectbox(
            "Retrieval Strategy",
            options=list(RAG_MODE_DESCRIPTIONS.keys()),
            index=0,
        )
        st.caption(RAG_MODE_DESCRIPTIONS[rag_mode])
        enable_web_fallback = True
        if rag_mode == "Corrective RAG (CRAG)":
            enable_web_fallback = st.toggle(
                "🌐 DuckDuckGo Web Search Fallback",
                value=True,
                help="If uploaded PDFs have no relevant chunks, automatically search DuckDuckGo.",
            )

    with st.container(border=True):
        st.markdown('<div class="sidebar-section-label">02 · Chunking Engine</div>', unsafe_allow_html=True)
        chunk_size = st.slider(
            "Chunk Size (chars)",
            min_value=200,
            max_value=2500,
            value=1000,
            step=100,
            help="Maximum characters per chunk. Changing this automatically rebuilds the FAISS index.",
        )
        max_overlap = max(0, min(600, chunk_size - 50))
        default_overlap = min(200, max_overlap)
        chunk_overlap = st.slider(
            "Chunk Overlap (chars)",
            min_value=0,
            max_value=max_overlap,
            value=default_overlap,
            step=50,
            help="Overlap between adjacent chunks to preserve sentence continuity.",
        )

    with st.container(border=True):
        st.markdown('<div class="sidebar-section-label">03 · Vector Retrieval</div>', unsafe_allow_html=True)
        k_value = st.slider(
            "Top-K Retrieved Chunks (k)",
            min_value=1,
            max_value=10,
            value=4,
            step=1,
            help="Number of top chunks passed to the LLM per query.",
        )

    with st.container(border=True):
        st.markdown('<div class="sidebar-section-label">04 · LLM Synthesis</div>', unsafe_allow_html=True)
        model_name = st.selectbox(
            "OpenAI Model",
            options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
            index=0,
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
            help="0.0 produces deterministic, strictly grounded answers.",
        )

    if "store" in st.session_state:
        st.markdown('<div class="sidebar-section-label">05 · Workspace Actions</div>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🔄 Re-index", use_container_width=True):
                st.session_state.pop("index_signature", None)
                st.rerun()
        with col_b:
            if st.button("🧹 Clear Q&A", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()


# --- 7. PDF Ingestion, Chunking, Metadata Extraction & FAISS Indexing ---
def build_vector_store(uploaded_files, chunk_size: int, chunk_overlap: int) -> tuple[FAISS, list, list[dict]]:
    """Load uploaded PDFs, split into chunks with preserved metadata, and index in FAISS."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = []
    doc_metadata_rows = []

    for uploaded_file in uploaded_files:
        tmp_path = None
        try:
            file_bytes = uploaded_file.getvalue()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(file_bytes)
                tmp_path = tmp_file.name

            docs = PyPDFLoader(tmp_path).load()
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name

            file_chunks = splitter.split_documents(docs)
            chunks.extend(file_chunks)

            first_meta = docs[0].metadata if docs else {}
            total_chars = sum(len(d.page_content) for d in docs)
            avg_chunk_len = (
                round(sum(len(c.page_content) for c in file_chunks) / len(file_chunks))
                if file_chunks
                else 0
            )
            doc_metadata_rows.append(
                {
                    "File Name": uploaded_file.name,
                    "Size (KB)": round(len(file_bytes) / 1024, 1),
                    "Pages": len(docs),
                    "Total Chars": total_chars,
                    "Chunks": len(file_chunks),
                    "Avg Chunk Chars": avg_chunk_len,
                    "PDF Title": str(first_meta.get("title") or "—"),
                    "Author": str(first_meta.get("author") or "—"),
                    "Creator": str(first_meta.get("creator") or "—"),
                    "Producer": str(first_meta.get("producer") or "—"),
                }
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    if not chunks:
        raise ValueError("No extractable text found in the uploaded PDFs.")

    store = FAISS.from_documents(chunks, OpenAIEmbeddings())
    return store, chunks, doc_metadata_rows


# --- 8. Retrieval, Context Formatting & Advanced RAG Strategy Engines ---
def format_sources(docs) -> list[str]:
    """Return deduplicated 'filename - page N' (or web URL) strings in retrieval order."""
    seen = set()
    sources = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown.pdf")
        raw_page = doc.metadata.get("page")
        if raw_page == "web":
            label = f"{source} (DuckDuckGo Web)"
        else:
            page = raw_page + 1 if isinstance(raw_page, int) else "?"
            label = f"{source} - page {page}"
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


def format_context(docs) -> str:
    """Format retrieved chunks with [filename - page N] or [Web URL] headers for the LLM."""
    parts = []
    for d in docs:
        source = d.metadata.get("source", "unknown.pdf")
        raw_page = d.metadata.get("page")
        if raw_page == "web":
            header = f"[Web: {d.metadata.get('title', source)} | {source}]"
        else:
            page = raw_page + 1 if isinstance(raw_page, int) else "?"
            header = f"[{source} - page {page}]"
        parts.append(f"{header}\n{d.page_content}")
    return "\n\n".join(parts)


def duckduckgo_web_search(query: str, max_results: int = 4) -> list[Document]:
    """Search DuckDuckGo and return results as LangChain Document objects."""
    results = DDGS().text(query, max_results=max_results)
    web_docs: list[Document] = []
    for item in results or []:
        title = item.get("title", "Web Result")
        href = item.get("href", "https://duckduckgo.com")
        body = item.get("body", "")
        web_docs.append(
            Document(
                page_content=f"{title}\n{body}".strip(),
                metadata={
                    "source": href,
                    "page": "web",
                    "title": title,
                    "provider": "DuckDuckGo",
                },
            )
        )
    return web_docs


def doc_key(doc) -> tuple:
    """Unique hashable key for deduplicating chunks across multiple retrieval passes."""
    return (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric/hyphen tokenizer for BM25 keyword matching."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def bm25_rank_chunks(query: str, chunks: list, top_n: int, k1: float = 1.5, b: float = 0.75) -> list[tuple[object, float]]:
    """Pure-Python BM25Okapi scorer over indexed chunks for exact keyword matching."""
    query_tokens = tokenize(query)
    if not query_tokens or not chunks:
        return []

    doc_tokens = [tokenize(c.page_content) for c in chunks]
    n_docs = len(chunks)
    avgdl = sum(len(t) for t in doc_tokens) / n_docs or 1.0

    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        for tok in set(tokens):
            df[tok] += 1

    scored = []
    for chunk, tokens in zip(chunks, doc_tokens):
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            n_q = df[term]
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            freq = tf[term]
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        if score > 0:
            scored.append((chunk, round(score, 3)))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_n]


def run_rag_pipeline(
    mode: str,
    question: str,
    store: FAISS,
    all_chunks: list,
    k: int,
    model_name: str,
    temperature: float,
    enable_web_fallback: bool = True,
) -> tuple[str, list, list[str]]:
    """Execute the selected RAG strategy and return (answer, docs, trace_steps)."""
    llm = ChatOpenAI(model=model_name, temperature=temperature)
    trace: list[str] = []

    if mode == "Standard RAG":
        docs = store.as_retriever(search_kwargs={"k": k}).invoke(question)
        trace.append(f"FAISS vector search returned top {len(docs)} chunks (k={k}).")
        answer = (RAG_PROMPT | llm).invoke({"context": format_context(docs), "question": question}).content
        return answer, docs, trace

    if mode == "Self-RAG":
        docs = store.as_retriever(search_kwargs={"k": k}).invoke(question)
        trace.append(f"Step 1 (Retrieve): FAISS returned {len(docs)} chunks.")
        context = format_context(docs)
        draft = (RAG_PROMPT | llm).invoke({"context": context, "question": question}).content
        trace.append(f"Step 2 (Draft Answer): {draft}")

        critique_raw = (SELF_RAG_CRITIQUE_PROMPT | llm).invoke(
            {"question": question, "context": context, "draft": draft}
        ).content
        verdict = "VERIFIED"
        critique_note = ""
        final_answer = draft
        for line in critique_raw.splitlines():
            if line.startswith("VERDICT:"):
                verdict = line.replace("VERDICT:", "", 1).strip()
            elif line.startswith("CRITIQUE:"):
                critique_note = line.replace("CRITIQUE:", "", 1).strip()
        if "FINAL_ANSWER:" in critique_raw:
            final_answer = critique_raw.split("FINAL_ANSWER:", 1)[1].strip()

        trace.append(f"Step 3 (Self-Critique Verdict): {verdict} — {critique_note}")
        return final_answer, docs, trace

    if mode == "Corrective RAG (CRAG)":
        docs = store.as_retriever(search_kwargs={"k": k}).invoke(question)
        relevant_docs = []
        for idx, d in enumerate(docs, start=1):
            grade = (CRAG_GRADE_PROMPT | llm).invoke({"question": question, "excerpt": d.page_content}).content.strip().upper()
            is_rel = "RELEVANT" in grade and "IRRELEVANT" not in grade
            trace.append(
                f"Initial Chunk #{idx} ({d.metadata.get('source')} p.{d.metadata.get('page', 0) + 1}): {grade}"
            )
            if is_rel:
                relevant_docs.append(d)

        if not relevant_docs:
            rewritten = (CRAG_REWRITE_PROMPT | llm).invoke({"question": question}).content.strip()
            trace.append(f"All initial chunks graded IRRELEVANT → Rewrote query to: '{rewritten}'")

            if enable_web_fallback:
                try:
                    web_docs = duckduckgo_web_search(rewritten, max_results=k)
                    if web_docs:
                        trace.append(
                            f"🌐 DuckDuckGo Web Search Fallback returned {len(web_docs)} results for '{rewritten}'."
                        )
                        answer = (RAG_PROMPT | llm).invoke(
                            {"context": format_context(web_docs), "question": question}
                        ).content
                        return answer, web_docs, trace
                    trace.append("🌐 DuckDuckGo returned no results; falling back to local FAISS re-search.")
                except Exception as web_exc:
                    trace.append(f"🌐 DuckDuckGo search failed ({web_exc}); falling back to local FAISS re-search.")

            retry_docs = store.as_retriever(search_kwargs={"k": k}).invoke(rewritten)
            for idx, d in enumerate(retry_docs, start=1):
                grade = (CRAG_GRADE_PROMPT | llm).invoke({"question": rewritten, "excerpt": d.page_content}).content.strip().upper()
                is_rel = "RELEVANT" in grade and "IRRELEVANT" not in grade
                trace.append(
                    f"Retry Chunk #{idx} ({d.metadata.get('source')} p.{d.metadata.get('page', 0) + 1}): {grade}"
                )
                if is_rel:
                    relevant_docs.append(d)
            docs = relevant_docs if relevant_docs else retry_docs
        else:
            docs = relevant_docs

        if not relevant_docs:
            trace.append("Corrective fallback: No relevant excerpts found in the uploaded PDFs.")
            return (
                "I checked the uploaded PDFs (including a corrective re-search), and none of the "
                "excerpts contain relevant information to answer this question.",
                docs,
                trace,
            )

        answer = (RAG_PROMPT | llm).invoke({"context": format_context(docs), "question": question}).content
        return answer, docs, trace

    if mode == "Fusion RAG":
        raw_queries = (FUSION_QUERY_PROMPT | llm).invoke({"question": question}).content
        variations = [q.strip("-• 1234567890.") for q in raw_queries.splitlines() if q.strip()]
        queries = [question] + variations[:3]
        trace.append(f"Generated {len(queries)} search queries: " + " | ".join(f'"{q}"' for q in queries))

        rrf_scores: dict[tuple, float] = {}
        doc_map: dict[tuple, object] = {}
        retriever = store.as_retriever(search_kwargs={"k": max(k, 4)})

        for q in queries:
            hits = retriever.invoke(q)
            for rank, d in enumerate(hits, start=1):
                key = doc_key(d)
                doc_map[key] = d
                rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60.0 + rank)

        ranked_keys = sorted(rrf_scores.keys(), key=lambda key: rrf_scores[key], reverse=True)[:k]
        docs = [doc_map[key] for key in ranked_keys]
        trace.append(
            "Reciprocal Rank Fusion (RRF) selected top "
            + f"{len(docs)} chunks (top RRF score: {rrf_scores[ranked_keys[0]]:.4f})."
            if ranked_keys
            else "No chunks retrieved."
        )
        answer = (RAG_PROMPT | llm).invoke({"context": format_context(docs), "question": question}).content
        return answer, docs, trace

    # BM25 Rerank
    bm25_hits = bm25_rank_chunks(question, all_chunks, top_n=max(k * 2, 6))
    vector_hits = store.as_retriever(search_kwargs={"k": max(k * 2, 6)}).invoke(question)

    candidates: dict[tuple, object] = {}
    bm25_score_map: dict[tuple, float] = {}
    for d, score in bm25_hits:
        key = doc_key(d)
        candidates[key] = d
        bm25_score_map[key] = score
    for d in vector_hits:
        candidates.setdefault(doc_key(d), d)

    trace.append(
        f"Hybrid recall: {len(bm25_hits)} BM25 keyword matches + {len(vector_hits)} FAISS matches → "
        f"{len(candidates)} unique candidates."
    )

    reranked = []
    for key, d in candidates.items():
        score_text = (RERANK_PROMPT | llm).invoke({"question": question, "excerpt": d.page_content}).content.strip()
        match = re.search(r"\d+", score_text)
        rel_score = min(10, int(match.group())) if match else 0
        reranked.append((rel_score, bm25_score_map.get(key, 0.0), d))

    reranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    docs = [item[2] for item in reranked[:k]]
    top_summary = ", ".join(
        f"{item[2].metadata.get('source')} p.{item[2].metadata.get('page', 0) + 1} (rerank={item[0]}/10, bm25={item[1]})"
        for item in reranked[:k]
    )
    trace.append(f"Reranked top {len(docs)} chunks: {top_summary}")

    answer = (RAG_PROMPT | llm).invoke({"context": format_context(docs), "question": question}).content
    return answer, docs, trace


# --- 9. Top Workbench Header & Visual Pipeline Diagram ---
has_index = "store" in st.session_state
if has_index:
    status_html = (
        f'<div class="status-chip status-ready">'
        f'<span class="status-dot"></span>INDEX READY · {st.session_state.chunk_count} CHUNKS'
        f"</div>"
    )
else:
    status_html = '<div class="status-chip status-idle">○ AWAITING DOCUMENTS</div>'

st.markdown(
    f"""
    <div class="workbench-header">
        <div>
            <div class="workbench-badge">⚡ Multi-PDF RAG Workbench · FAISS + OpenAI</div>
            <h1 class="workbench-title">Multi-PDF RAG Studio</h1>
            <p class="workbench-subtitle">
                Index multiple PDFs into a unified vector store, compare 5 RAG strategies live, and inspect source-level evidence.
            </p>
        </div>
        {status_html}
    </div>
    <div class="pipeline-flow">
        <div class="pipe-node">
            <div class="pipe-step">01 · Ingest</div>
            <div class="pipe-name">📄 PyPDFLoader</div>
        </div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-node">
            <div class="pipe-step">02 · Split</div>
            <div class="pipe-name">✂️ {chunk_size} / {chunk_overlap}</div>
        </div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-node">
            <div class="pipe-step">03 · Strategy</div>
            <div class="pipe-name">🧠 {html.escape(rag_mode)} (k={k_value})</div>
        </div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-node">
            <div class="pipe-step">04 · Synthesize</div>
            <div class="pipe-name">✨ {html.escape(model_name)}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 10. Multi-PDF Upload & Automatic Index Rebuild Check ---
files = st.file_uploader(
    "📁 Upload PDF Corpus (select multiple PDFs at once — try sample_pdfs/policy.pdf, handbook.pdf, cafeteria_menu.pdf)",
    type="pdf",
    accept_multiple_files=True,
    help="Drag and drop multiple PDF documents or click Browse files to build a unified FAISS index.",
)

if not files:
    st.info("Upload one or more PDF files above to build the FAISS vector database and unlock the workbench.")
    st.stop()

# Track uploaded files + chunking parameters so we only re-index when they change
file_signature = tuple((f.name, f.size) for f in files)
index_signature = (file_signature, chunk_size, chunk_overlap)

if st.session_state.get("index_signature") != index_signature:
    with st.spinner(
        f"Building FAISS index for {len(files)} PDF(s) · chunk_size={chunk_size}, overlap={chunk_overlap}..."
    ):
        try:
            store, chunks, doc_metadata_rows = build_vector_store(
                files, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
        except Exception as exc:
            st.error(f"Failed to process PDFs: {exc}")
            st.stop()

    st.session_state.store = store
    st.session_state.chunks = chunks
    st.session_state.chunk_count = len(chunks)
    st.session_state.doc_metadata_rows = doc_metadata_rows
    st.session_state.index_signature = index_signature
    st.session_state.uploaded_names = [f.name for f in files]
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    st.rerun()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- 11. Telemetry KPI Strip ---
doc_rows = st.session_state.doc_metadata_rows
total_pages = sum(row["Pages"] for row in doc_rows)
total_size_kb = round(sum(row["Size (KB)"] for row in doc_rows), 1)
max_doc_chunks = max((row["Chunks"] for row in doc_rows), default=1)

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Documents</div>
            <div class="kpi-value">{len(doc_rows)}</div>
            <div class="kpi-sub">{total_size_kb} KB total corpus</div>
        </div>
        <div class="kpi-card" style="border-top-color: #38bdf8;">
            <div class="kpi-label">Total Pages</div>
            <div class="kpi-value">{total_pages}</div>
            <div class="kpi-sub">Parsed via PyPDFLoader</div>
        </div>
        <div class="kpi-card" style="border-top-color: #10b981;">
            <div class="kpi-label">Indexed Chunks</div>
            <div class="kpi-value">{st.session_state.chunk_count}</div>
            <div class="kpi-sub">{chunk_size} chars / {chunk_overlap} overlap</div>
        </div>
        <div class="kpi-card" style="border-top-color: #f59e0b;">
            <div class="kpi-label">Active Strategy</div>
            <div class="kpi-value">k = {k_value}</div>
            <div class="kpi-sub">{html.escape(rag_mode)} · {html.escape(model_name)}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 12. Three-Tab Workbench (Q&A, Document Metadata, Chunk Lab) ---
tab_qa, tab_meta, tab_lab = st.tabs(
    ["💬 Ask & Cite", "📋 Document Metadata", "📊 Chunk & Retrieval Lab"]
)

# Tab 1: Retrieval-Augmented Q&A with Strategy Execution Trace & Evidence Inspector
with tab_qa:
    with st.expander("🧪 Sample Questions to Test Each RAG Strategy (using sample_pdfs/)", expanded=False):
        st.markdown(
            """
            - **Self-RAG:** `What is the leave entitlement for new joiners, and is there a remote-work stipend?`
            - **Corrective RAG (CRAG):** `What is the 2026 California parental leave law?`
            - **Fusion RAG:** `How many days off do newly hired employees receive?`
            - **BM25 Rerank:** `What does policy HR-LV-2026 state?`
            """
        )

    with st.form("rag_query_form", clear_on_submit=True):
        q_col, btn_col = st.columns([5, 1])
        with q_col:
            question = st.text_input(
                "Ask a question across your PDFs",
                placeholder=f"[{rag_mode}] Ask a question across your uploaded PDFs...",
                label_visibility="collapsed",
            )
        with btn_col:
            submitted = st.form_submit_button("Ask AI →", use_container_width=True, type="primary")

    if submitted and question.strip():
        with st.spinner(f"Running {rag_mode} (k={k_value})..."):
            answer_text, docs, trace_steps = run_rag_pipeline(
                mode=rag_mode,
                question=question,
                store=st.session_state.store,
                all_chunks=st.session_state.chunks,
                k=k_value,
                model_name=model_name,
                temperature=temperature,
                enable_web_fallback=enable_web_fallback,
            )

        st.session_state.chat_history.insert(
            0,
            {
                "question": question,
                "answer": answer_text,
                "sources": format_sources(docs),
                "docs": docs,
                "trace": trace_steps,
                "mode": rag_mode,
                "k": k_value,
                "model": model_name,
            },
        )

    if not st.session_state.chat_history:
        st.caption(
            f"Indexed {', '.join(st.session_state.uploaded_names)} ({st.session_state.chunk_count} chunks). "
            "Pick any RAG strategy in the sidebar and ask a question above."
        )

    for item in st.session_state.chat_history:
        st.markdown(
            f'<div class="question-bubble">'
            f'<span>🙋 {html.escape(item["question"])}</span>'
            f'<span class="mode-pill">{html.escape(item.get("mode", "Standard RAG"))}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        safe_answer = html.escape(item["answer"]).replace("\n", "<br>")
        st.markdown(f'<div class="answer-panel">{safe_answer}</div>', unsafe_allow_html=True)

        if item["sources"]:
            chips = "".join(f'<span class="source-chip">📄 {html.escape(s)}</span>' for s in item["sources"])
            st.markdown(f"**Sources:** {chips}", unsafe_allow_html=True)
            st.caption(f"Sources: {' | '.join(item['sources'])}")

        if item.get("trace"):
            with st.expander(f"🧠 {item.get('mode', 'RAG')} Execution Trace", expanded=False):
                for step in item["trace"]:
                    st.markdown(f"- {step}")

        with st.expander(
            f"🔍 Retrieved Evidence & Metadata ({len(item['docs'])} chunks · k={item['k']} · {item['model']})",
            expanded=False,
        ):
            for idx, doc in enumerate(item["docs"], start=1):
                source = doc.metadata.get("source", "unknown.pdf")
                raw_page = doc.metadata.get("page")
                if raw_page == "web":
                    st.markdown(
                        f"**Rank #{idx}** — 🌐 `{source}` · `{len(doc.page_content)} chars`"
                    )
                else:
                    page = raw_page + 1 if isinstance(raw_page, int) else "?"
                    st.markdown(
                        f"**Rank #{idx}** — `{source}` · **Page {page}** · `{len(doc.page_content)} chars`"
                    )
                st.text(doc.page_content)
                st.json(doc.metadata)
                if idx < len(item["docs"]):
                    st.divider()

# Tab 2: Detailed Uploaded PDF Metadata Table & Animated Progress Cards
with tab_meta:
    st.subheader("Uploaded Corpus Metadata")
    st.dataframe(doc_rows, use_container_width=True, hide_index=True)

    st.subheader("Per-Document Breakdown")
    card_cols = st.columns(2)
    for idx, row in enumerate(doc_rows):
        share_pct = round((row["Chunks"] / max_doc_chunks) * 100) if max_doc_chunks else 0
        with card_cols[idx % 2]:
            st.markdown(
                f"""
                <div class="meta-card">
                    <div class="meta-card-title">📄 {html.escape(row['File Name'])}</div>
                    <div class="meta-kv">
                        Size: {row['Size (KB)']} KB &nbsp;|&nbsp; Pages: {row['Pages']} &nbsp;|&nbsp; Chunks: {row['Chunks']}<br>
                        Total Chars: {row['Total Chars']:,} &nbsp;|&nbsp; Avg Chunk: {row['Avg Chunk Chars']} chars<br>
                        Title: {html.escape(row['PDF Title'])}<br>
                        Author: {html.escape(row['Author'])} &nbsp;|&nbsp; Creator: {html.escape(row['Creator'])}<br>
                        Producer: {html.escape(row['Producer'])}
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width: {share_pct}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# Tab 3: Visual Chunk Diagnostics & Full/Configurable Chunk Inspector
with tab_lab:
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Chunks per Document")
        st.bar_chart({row["File Name"]: row["Chunks"] for row in doc_rows})
    with chart_col2:
        st.subheader("Chunk Length Distribution (chars)")
        chunk_lengths = {
            f"C{i}": len(c.page_content) for i, c in enumerate(st.session_state.chunks, start=1)
        }
        st.bar_chart(chunk_lengths)

    st.subheader("Indexed Chunks Inspector")
    total_chunks = len(st.session_state.chunks)
    show_all = st.toggle(f"Show all {total_chunks} chunks", value=(total_chunks <= 20))
    preview_limit = total_chunks if show_all else min(5, total_chunks)

    for i, chunk in enumerate(st.session_state.chunks[:preview_limit], start=1):
        src = chunk.metadata.get("source", "unknown.pdf")
        pg = chunk.metadata["page"] + 1 if isinstance(chunk.metadata.get("page"), int) else "?"
        with st.expander(f"Chunk {i} of {total_chunks} · {src} (Page {pg}, {len(chunk.page_content)} chars)"):
            st.text(chunk.page_content)
            st.json(chunk.metadata)
