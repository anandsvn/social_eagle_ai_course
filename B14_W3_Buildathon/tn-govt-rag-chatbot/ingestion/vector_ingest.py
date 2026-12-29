import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

INPUT_MD_PATH = PROJECT_ROOT / "data" / "tn_govt_data.md"
INDEX_DIR = PROJECT_ROOT / "data" / "faiss_index"
CHUNKS_JSON_PATH = INDEX_DIR / "chunks.json"

EMBEDDING_MODEL = "text-embedding-3-small"


def load_and_chunk_markdown(md_path: Path) -> list[Document]:
    """Split Markdown by headers first, then recursively into balanced chunks."""
    if not md_path.exists():
        raise FileNotFoundError(
            f"Markdown file not found at {md_path}. Run scraper.py first."
        )

    raw_text = md_path.read_text(encoding="utf-8")

    # 1. Preserve logical hierarchy as metadata
    headers_to_split_on = [
        ("#", "doc_title"),
        ("##", "scheme_scope"),
        ("###", "state"),
        ("####", "scheme_name"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    header_docs = md_splitter.split_text(raw_text)

    # 2. Sub-split large tables/sections without losing context
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n|", "\n", ". ", " ", ""],
    )
    split_docs = text_splitter.split_documents(header_docs)

    # 3. Inject breadcrumb path + unique chunk_id (helps BM25, FAISS, and RRF deduplication)
    final_docs: list[Document] = []
    for idx, doc in enumerate(split_docs):
        meta = dict(doc.metadata)
        breadcrumb_parts = [
            meta.get("scheme_scope"),
            meta.get("state"),
            meta.get("scheme_name"),
        ]
        breadcrumb = " > ".join(part for part in breadcrumb_parts if part)

        enriched_text = (
            f"[Context: {breadcrumb}]\n{doc.page_content.strip()}"
            if breadcrumb
            else doc.page_content.strip()
        )

        meta["chunk_id"] = f"chunk_{idx:03d}"
        meta["source"] = str(md_path.name)
        meta["breadcrumb"] = breadcrumb or "General"

        final_docs.append(Document(page_content=enriched_text, metadata=meta))

    return final_docs


def save_chunks_json(docs: list[Document], output_path: Path) -> None:
    """Save chunks as readable JSON so BM25 can load cleanly without pickle version issues."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in docs
    ]
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def build_and_save_indexes() -> None:
    print(f"Loading Markdown from: {INPUT_MD_PATH}")
    chunks = load_and_chunk_markdown(INPUT_MD_PATH)
    print(f"Created {len(chunks)} enriched chunks.")

    # Preview first 3 chunk headers
    print("\n--- Sample Chunks ---")
    for doc in chunks[:3]:
        print(
            f"  {doc.metadata['chunk_id']} | "
            f"{doc.metadata['breadcrumb']} | "
            f"{len(doc.page_content)} chars"
        )

    # 1. Build & save FAISS Vector Index
    print(f"\nGenerating embeddings with {EMBEDDING_MODEL} and building FAISS index...")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(chunks, embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(INDEX_DIR))
    print(f"Saved FAISS index to: {INDEX_DIR}")

    # 2. Save chunks JSON for BM25
    save_chunks_json(chunks, CHUNKS_JSON_PATH)
    print(f"Saved BM25 chunks to: {CHUNKS_JSON_PATH}")

    # 3. Quick sanity test on both FAISS and BM25
    test_query = "What is the subsidy for replacing old pumpsets below 5 HP for SC/ST farmers?"
    print(f"\n--- Sanity Test Query ---\nQ: {test_query}")

    faiss_hits = vector_store.similarity_search(test_query, k=2)
    print("\nTop 2 FAISS (Vector) hits:")
    for doc in faiss_hits:
        print(f"  - {doc.metadata['chunk_id']} | {doc.metadata['breadcrumb']}")

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 2
    bm25_hits = bm25_retriever.invoke(test_query)
    print("\nTop 2 BM25 (Keyword) hits:")
    for doc in bm25_hits:
        print(f"  - {doc.metadata['chunk_id']} | {doc.metadata['breadcrumb']}")


if __name__ == "__main__":
    build_and_save_indexes()
