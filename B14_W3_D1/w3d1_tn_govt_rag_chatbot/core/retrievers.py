import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flashrank import Ranker, RerankRequest
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_neo4j import Neo4jGraph
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

INDEX_DIR = PROJECT_ROOT / "data" / "faiss_index"
CHUNKS_JSON_PATH = INDEX_DIR / "chunks.json"

EMBEDDING_MODEL = "text-embedding-3-small"
FLASHRANK_MODEL = "ms-marco-MiniLM-L-12-v2"


class ExtractedEntities(BaseModel):
    entities: list[str] = Field(
        description=(
            "Key entity names mentioned or implied in the query: scheme names, "
            "departments, districts, crops, beneficiaries, or officer titles."
        )
    )


class CompressedChunk(BaseModel):
    chunk_index: int
    relevant_excerpt: str = Field(
        description=(
            "Verbatim sentences/lines from this chunk that directly help answer the query. "
            "Empty string if nothing in the chunk is relevant."
        )
    )


class CompressedContextList(BaseModel):
    chunks: list[CompressedChunk]


class HybridRetriever:
    """Unified retriever for FAISS Vector DB, BM25, FlashRank Re-ranker, and Neo4j Graph."""

    def __init__(self) -> None:
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        self.vector_store = FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )

        raw_chunks = json.loads(CHUNKS_JSON_PATH.read_text(encoding="utf-8"))
        self.documents = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in raw_chunks
        ]
        self.bm25_retriever = BM25Retriever.from_documents(self.documents)

        try:
            self.reranker: Ranker | None = Ranker(model_name=FLASHRANK_MODEL)
        except Exception as exc:
            print(f"Warning: FlashRank unavailable ({exc}); falling back to RRF order.")
            self.reranker = None

        self._graph: Neo4jGraph | None = None
        self._entity_extractor = ChatOpenAI(
            model="gpt-4o-mini", temperature=0
        ).with_structured_output(ExtractedEntities)
        self._context_compressor = ChatOpenAI(
            model="gpt-4o-mini", temperature=0
        ).with_structured_output(CompressedContextList)

    @property
    def graph(self) -> Neo4jGraph | None:
        if self._graph is None:
            uri = os.getenv("NEO4J_URI")
            username = os.getenv("NEO4J_USERNAME")
            password = os.getenv("NEO4J_PASSWORD")
            if not all([uri, username, password]):
                return None
            try:
                self._graph = Neo4jGraph(
                    url=uri,
                    username=username,
                    password=password,
                    refresh_schema=False,
                )
            except Exception:
                return None
        return self._graph

    def _reciprocal_rank_fusion(
        self, ranked_lists: list[list[Document]], k: int = 60
    ) -> list[Document]:
        """Merge multiple ranked document lists into one deduplicated RRF-scored list."""
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for doc_list in ranked_lists:
            for rank, doc in enumerate(doc_list, start=1):
                doc_id = doc.metadata.get("chunk_id") or doc.page_content[:80]
                doc_map[doc_id] = doc
                scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))

        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        fused_docs: list[Document] = []
        for doc_id in sorted_ids:
            doc = doc_map[doc_id]
            doc.metadata["rrf_score"] = round(scores[doc_id], 5)
            fused_docs.append(doc)
        return fused_docs

    def _rerank_documents(
        self,
        query: str,
        docs: list[Document],
        top_n: int = 5,
        min_score: float = 0.15,
    ) -> list[Document]:
        """Re-rank candidate documents using FlashRank and filter low-relevance tail chunks."""
        if not docs:
            return []
        if self.reranker is None:
            return docs[: min(top_n, 3)]

        passages = [
            {"id": idx, "text": doc.page_content, "meta": doc.metadata}
            for idx, doc in enumerate(docs)
        ]
        rerank_request = RerankRequest(query=query, passages=passages)
        results = self.reranker.rerank(rerank_request)

        reranked_docs: list[Document] = []
        for idx, item in enumerate(results[:top_n]):
            score = round(float(item["score"]), 4)
            if idx >= 2 and score < min_score:
                continue
            meta = dict(item["meta"])
            meta["rerank_score"] = score
            reranked_docs.append(Document(page_content=item["text"], metadata=meta))
        return reranked_docs

    def retrieve_text_chunks(
        self,
        queries: list[str],
        use_vector: bool = True,
        use_bm25: bool = True,
        use_rerank: bool = True,
        fetch_k: int = 10,
        top_n: int = 5,
    ) -> list[Document]:
        """Run FAISS + BM25 across one or more queries, fuse with RRF, and re-rank."""
        if not (use_vector or use_bm25):
            return []

        ranked_lists: list[list[Document]] = []
        self.bm25_retriever.k = fetch_k

        for q in queries:
            if use_vector:
                ranked_lists.append(self.vector_store.similarity_search(q, k=fetch_k))
            if use_bm25:
                ranked_lists.append(self.bm25_retriever.invoke(q))

        fused_docs = self._reciprocal_rank_fusion(ranked_lists)
        candidates = fused_docs[:15]

        if use_rerank:
            ranked = self._rerank_documents(queries[0], candidates, top_n=top_n)
        else:
            ranked = candidates[:top_n]
        return self._compress_chunks(queries[0], ranked)

    def _compress_chunks(self, query: str, docs: list[Document]) -> list[Document]:
        """Extract only verbatim relevant lines per chunk to remove metadata/table noise."""
        if not docs:
            return []

        chunks_block = "\n\n".join(
            f"[CHUNK {idx}]\n{doc.page_content}" for idx, doc in enumerate(docs)
        )
        prompt = f"""Extract ONLY the verbatim sentences/facts from each chunk that directly answer or support answering the User Question.

Rules:
- Copy exact facts, numbers, eligibility rules, benefits, districts, and officer titles verbatim (never paraphrase or invent).
- Drop boilerplate metadata lines (e.g., Source URL, Concerned Department, Organisation Name, Sponsored By, Scheme Type, Uploaded Documents) unless the question specifically asks for them.
- Drop neighboring unrelated schemes or unrelated table rows.
- Include the scheme name header if present so context remains clear.
- If a chunk has NOTHING relevant to the question, return an empty string for relevant_excerpt.

User Question:
{query}

Chunks:
{chunks_block}"""
        try:
            res = self._context_compressor.invoke(prompt)
            by_idx = {c.chunk_index: c.relevant_excerpt.strip() for c in res.chunks}
            compressed: list[Document] = []
            for idx, doc in enumerate(docs):
                excerpt = by_idx.get(idx, "")
                if excerpt:
                    meta = dict(doc.metadata)
                    compressed.append(Document(page_content=excerpt, metadata=meta))
            return compressed or docs[:1]
        except Exception as exc:
            print(f"Context compression warning: {exc}")
            return docs

    @staticmethod
    def _build_lucene_query(entity: str) -> str:
        """Sanitize an entity string into a safe Lucene prefix query."""
        cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", entity)
        stopwords = {"the", "for", "and", "of", "in", "to", "scheme", "schemes", "under"}
        tokens = [
            t for t in cleaned.split() if len(t) >= 2 and t.lower() not in stopwords
        ]
        if not tokens:
            tokens = [t for t in cleaned.split() if len(t) >= 2]
        return " OR ".join(f"{t}*" for t in tokens[:6])

    def _extract_query_entities(self, query: str) -> list[str]:
        """Extract key entities from user question to look up in Neo4j."""
        try:
            result = self._entity_extractor.invoke(
                f"Extract the key entities (schemes, departments, districts, crops, "
                f"officers, beneficiaries) from this question.\n"
                f"Question: {query}"
            )
            return result.entities or [query]
        except Exception:
            return [query]

    def retrieve_graph_facts(
        self, query: str, max_triples: int = 25
    ) -> tuple[list[str], list[str]]:
        """Query Neo4j for entity-to-entity relationships relevant to the question."""
        if self.graph is None:
            return [], []

        entities = self._extract_query_entities(query)
        seen_triples: set[tuple[str, str, str]] = set()
        facts: list[str] = []

        cypher = """
        CALL db.index.fulltext.queryNodes('entity_id_index', $lucene_query, {limit: 5})
        YIELD node, score
        MATCH (node)-[r]-(neighbor:__Entity__)
        WHERE type(r) <> 'MENTIONS'
        RETURN
            CASE WHEN startNode(r) = node THEN node.id ELSE neighbor.id END AS source,
            type(r) AS relation,
            CASE WHEN startNode(r) = node THEN neighbor.id ELSE node.id END AS target,
            score
        ORDER BY score DESC
        LIMIT $limit
        """

        for entity in entities:
            lucene_query = self._build_lucene_query(entity)
            if not lucene_query:
                continue
            try:
                rows = self.graph.query(
                    cypher, params={"lucene_query": lucene_query, "limit": 15}
                )
            except Exception as exc:
                print(f"Neo4j query warning for '{entity}': {exc}")
                continue

            for row in rows:
                triple = (row["source"], row["relation"], row["target"])
                if triple not in seen_triples:
                    seen_triples.add(triple)
                    facts.append(f"({triple[0]}) -[:{triple[1]}]-> ({triple[2]})")
                if len(facts) >= max_triples:
                    break
            if len(facts) >= max_triples:
                break

        return facts, entities

    def retrieve(
        self,
        queries: list[str],
        use_vector: bool = True,
        use_bm25: bool = True,
        use_rerank: bool = True,
        use_neo4j: bool = True,
        top_n: int = 5,
    ) -> dict[str, Any]:
        """Run selected retrievers and return separated Vector/BM25 and Neo4j contexts."""
        primary_query = queries[0]

        text_docs = self.retrieve_text_chunks(
            queries=queries,
            use_vector=use_vector,
            use_bm25=use_bm25,
            use_rerank=use_rerank,
            top_n=top_n,
        )

        graph_facts: list[str] = []
        extracted_entities: list[str] = []
        if use_neo4j:
            graph_facts, extracted_entities = self.retrieve_graph_facts(primary_query)

        vector_context = "\n\n---\n\n".join(
            f"[Chunk {doc.metadata.get('chunk_id')} | Score: {doc.metadata.get('rerank_score', 'N/A')}]\n"
            f"{doc.page_content}"
            for doc in text_docs
        )
        graph_context = "\n".join(f"- {fact}" for fact in graph_facts)

        return {
            "vector_docs": text_docs,
            "vector_context": vector_context,
            "graph_facts": graph_facts,
            "graph_entities": extracted_entities,
            "graph_context": graph_context,
        }
