import argparse
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph
from langchain_openai import ChatOpenAI
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

INPUT_MD_PATH = PROJECT_ROOT / "data" / "tn_govt_schemes.md"
LLM_MODEL = "gpt-4o-mini"

ALLOWED_NODES = [
    "Scheme",
    "Department",
    "District",
    "Organisation",
    "Sponsor",
    "Officer",
    "Beneficiary",
    "Benefit",
    "Crop",
]

ALLOWED_RELATIONSHIPS = [
    "OPERATED_IN",
    "SPONSORED_BY",
    "ADMINISTERED_BY",
    "CONTACT_OFFICER",
    "ELIGIBLE_FOR",
    "OFFERS_BENEFIT",
    "COVERS_CROP",
    "PART_OF",
]


def load_graph_chunks(md_path: Path) -> list[Document]:
    """Load Markdown into scheme-level chunks so details stay together."""
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found at {md_path}.")

    raw_text = md_path.read_text(encoding="utf-8")

    headers_to_split_on = [
        ("#", "doc_title"),
        ("##", "department"),
        ("###", "scheme_name"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    header_docs = md_splitter.split_text(raw_text)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2500,
        chunk_overlap=200,
        separators=["\n\n", "\n- ", "\n", ". ", " ", ""],
    )
    split_docs = text_splitter.split_documents(header_docs)

    final_docs: list[Document] = []
    for idx, doc in enumerate(split_docs):
        if len(doc.page_content.strip()) < 120:
            continue

        meta = dict(doc.metadata)
        breadcrumb_parts = [
            meta.get("department"),
            meta.get("scheme_name"),
        ]
        breadcrumb = " > ".join(part for part in breadcrumb_parts if part)

        enriched_text = (
            f"[Context: {breadcrumb}]\n{doc.page_content.strip()}"
            if breadcrumb
            else doc.page_content.strip()
        )
        meta["graph_chunk_id"] = f"gchunk_{idx:03d}"
        meta["breadcrumb"] = breadcrumb or "General"
        final_docs.append(Document(page_content=enriched_text, metadata=meta))

    return final_docs


def connect_neo4j() -> Neo4jGraph:
    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    if not all([uri, username, password]):
        raise ValueError(
            "Missing Neo4j credentials! Set NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD in .env"
        )

    print(f"Connecting to Neo4j at {uri}...")
    return Neo4jGraph(url=uri, username=username, password=password, refresh_schema=False)


def ingest_to_neo4j(clear_existing: bool = False) -> None:
    graph = connect_neo4j()

    if clear_existing:
        print("Clearing existing graph data...")
        graph.query("MATCH (n) DETACH DELETE n")

    chunks = load_graph_chunks(INPUT_MD_PATH)
    print(f"Prepared {len(chunks)} chunks for Knowledge Graph extraction.")

    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=ALLOWED_RELATIONSHIPS,
        strict_mode=True,
    )

    total_nodes = 0
    total_rels = 0

    for i, doc in enumerate(chunks, start=1):
        print(f"[{i}/{len(chunks)}] Extracting graph for: {doc.metadata['breadcrumb']}")
        graph_docs = transformer.convert_to_graph_documents([doc])

        n_count = len(graph_docs[0].nodes) if graph_docs else 0
        r_count = len(graph_docs[0].relationships) if graph_docs else 0
        total_nodes += n_count
        total_rels += r_count
        print(f"    -> Extracted {n_count} nodes, {r_count} relationships")

        graph.add_graph_documents(
            graph_docs,
            baseEntityLabel=True,
            include_source=True,
        )

    graph.query(
        "CREATE FULLTEXT INDEX entity_id_index IF NOT EXISTS "
        "FOR (e:__Entity__) ON EACH [e.id]"
    )
    graph.refresh_schema()

    print("\n--- Neo4j Ingestion Summary ---")
    node_stats = graph.query("MATCH (n:__Entity__) RETURN count(n) AS unique_entities")
    rel_stats = graph.query(
        "MATCH (:__Entity__)-[r]->(:__Entity__) RETURN count(r) AS entity_relationships"
    )
    print(f"Raw extracted: {total_nodes} nodes, {total_rels} relationships")
    print(
        f"Stored in Neo4j: {node_stats[0]['unique_entities']} unique entities, "
        f"{rel_stats[0]['entity_relationships']} entity-to-entity relationships"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest TN Govt schemes into Neo4j.")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear all existing nodes/relationships in Neo4j before ingesting.",
    )
    args = parser.parse_args()
    ingest_to_neo4j(clear_existing=args.clear)
