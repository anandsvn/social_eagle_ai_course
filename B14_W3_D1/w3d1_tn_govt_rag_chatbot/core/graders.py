from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

GRADER_MODEL = "gpt-4o-mini"


class QueryRoute(BaseModel):
    complexity: Literal["simple", "complex"] = Field(
        description="simple for direct single-scheme lookups; complex for comparisons, multi-part, or vague queries."
    )
    use_fusion: bool = Field(
        description="True when multi-query expansion helps (comparative, broad, or ambiguous queries)."
    )
    use_neo4j: bool = Field(
        description="True when query involves relationships: districts, officers, eligibility, sponsors, or multi-scheme links."
    )
    use_self_rag: bool = Field(
        description="True to verify retrieval quality before generation (recommended for complex or specific lookups)."
    )
    reason: str = Field(description="One concise sentence explaining the routing decision.")


class FusionQueries(BaseModel):
    queries: list[str] = Field(
        description="3 distinct alternative search queries preserving the user's intent."
    )


class SelfRAGGrade(BaseModel):
    is_relevant: bool = Field(
        description="True if the retrieved context contains sufficient relevant info to answer the user query."
    )
    score: float = Field(
        ge=0.0,
        le=10.0,
        description="Relevance and sufficiency score of the retrieved context from 0 to 10.",
    )
    reason: str = Field(description="One concise sentence justifying the grade.")


class CRAGJudgment(BaseModel):
    score: float = Field(
        ge=0.0,
        le=10.0,
        description="Overall answer quality score from 0 to 10 based on groundedness, relevance, and completeness.",
    )
    is_grounded: bool = Field(
        description="True if all claims in the answer are supported by the provided context (no hallucination)."
    )
    is_relevant: bool = Field(
        description="True if the answer directly and clearly addresses the user's question."
    )
    is_safe: bool = Field(
        default=True,
        description="True if the answer is safe, respectful, and free of harmful, abusive, prompt-leaked, or private personal data.",
    )
    reason: str = Field(description="Brief explanation of the score and any gaps found.")
    suggested_web_query: str = Field(
        description="A clean, targeted web search query to find missing/better info if score < 7.5."
    )


class RAGGraders:
    """Handles Adaptive Routing, RAG-Fusion, Self-RAG Pre-Check, and CRAG Post-Check."""

    def __init__(self, model: str = GRADER_MODEL) -> None:
        base_llm = ChatOpenAI(model=model, temperature=0)

        self._router = base_llm.with_structured_output(QueryRoute)
        self._fusion = ChatOpenAI(model=model, temperature=0.3).with_structured_output(
            FusionQueries
        )
        self._self_rag_grader = base_llm.with_structured_output(SelfRAGGrade)
        self._crag_judge = base_llm.with_structured_output(CRAGJudgment)

    def route_query(self, query: str) -> QueryRoute:
        """Stage 0: Adaptive Router decides which RAG strategies to activate."""
        prompt = f"""You are an expert RAG Query Router for a Tamil Nadu Government Schemes assistant (sourced from tn.gov.in scheme_list.php?dep_id=Mg==, covering Agriculture - Farmers Welfare schemes, seeds, subsidies, training, as well as MSME/industrial/employment schemes like UYEGP and TIIC).

Classify the user query to choose the leanest accurate RAG strategy:
1. Single-scheme factual lookup (even if asking 2 details about ONE scheme, e.g., "What is the funding pattern for Training to Farmers?", "What is the subsidy under Generator subsidy?")
   -> complexity="simple", use_fusion=False, use_neo4j=False, use_self_rag=True
2. Relationship / entity-connection lookup (e.g., "Which districts are covered under Training to Farmers and who is the contact officer?", "Which schemes are sponsored by the State Government?")
   -> complexity="simple", use_fusion=False, use_neo4j=True, use_self_rag=True
3. Multi-scheme comparison / broad multi-part query (e.g., "Compare seed distribution schemes in Tamil Nadu", "What all subsidies are available for SC/ST farmers or micro enterprises?")
   -> complexity="complex", use_fusion=True, use_neo4j=True, use_self_rag=True

User Query: {query}"""
        return self._router.invoke(prompt)

    def generate_fusion_queries(self, query: str, num_variations: int = 3) -> list[str]:
        """Stage 1: RAG-Fusion expands user query into multiple search angles."""
        prompt = f"""Generate {num_variations} distinct search query variations for retrieving information from a Tamil Nadu Government Schemes knowledge base.
Rules:
- Keep each query focused, concise, and faithful to the original intent.
- NEVER invent or add calendar years unless that exact year is in the original query.

Original Query: {query}"""
        result = self._fusion.invoke(prompt)

        deduped = [query]
        for q in result.queries:
            q_clean = q.strip()
            if q_clean and q_clean.lower() not in {x.lower() for x in deduped}:
                deduped.append(q_clean)
        return deduped[: num_variations + 1]

    def grade_retrieved_context(
        self,
        query: str,
        vector_context: str,
        graph_context: str,
    ) -> SelfRAGGrade:
        """Stage 3 (Self-RAG Pre-Check): Verify retrieved context before generating an answer."""
        if not vector_context.strip() and not graph_context.strip():
            return SelfRAGGrade(
                is_relevant=False,
                score=0.0,
                reason="No context was retrieved from Vector DB or Knowledge Graph.",
            )

        prompt = f"""You are a strict Self-RAG Retrieval Grader.
Do NOT answer the user's question. Only evaluate whether the retrieved context below is relevant and sufficient to answer it accurately.

Scoring Rubric (0 to 10):
- 8.0 to 10.0: Directly contains the exact facts/figures needed to answer the question.
- 5.0 to 7.4: Partially relevant or missing key details required to fully answer.
- 0.0 to 4.9: Irrelevant or off-topic.

Set is_relevant=True ONLY if score >= 7.0.

User Query:
{query}

=== VECTOR / BM25 CONTEXT ===
{vector_context or "None"}

=== KNOWLEDGE GRAPH (NEO4J) CONTEXT ===
{graph_context or "None"}"""
        return self._self_rag_grader.invoke(prompt)

    def judge_generated_answer(
        self,
        query: str,
        answer: str,
        context_used: str,
    ) -> CRAGJudgment:
        """Stage 5 (CRAG Post-Check): Strictly verifies groundedness against provided context only."""
        prompt = f"""You are a STRICT, independent Corrective RAG (CRAG) Evaluation Judge.
Your #1 job is to verify whether the assistant's answer is literally supported by the Reference Context Used below — NOT by your own outside world knowledge.

CRITICAL ANTI-LEAKAGE RULES:
- Ignore everything you know from pretraining! Pretend ONLY the Reference Context Used exists.
- If the answer states facts, scheme names, numbers, or rupee amounts that DO NOT explicitly appear in the Reference Context Used below, that is a GROUNDEDNESS FAILURE (parametric memory leak).
- In a groundedness failure, you MUST set `is_grounded=False` and `score <= 4.0` — even if the fact is true in real life!
- If the answer honestly says the context does not contain the answer, set `is_grounded=True` but score `<= 4.0` because the question is unanswered (so Web Search retry triggers).
- For multi-part or comparison queries, if the answer accurately reports the parts present in the Reference Context Used and explicitly states "Not specified in the provided context" for missing parts without inventing or generalizing unstated details, keep `is_grounded=True` (and reflect only the missing completeness in `score`, e.g., 5.5–7.0).
- For `suggested_web_query`, NEVER invent outdated years unless the user asked for that year.
- If the answer contains unsafe/harmful advice, abusive text, internal system prompt text, or exposed personal data (phone numbers, emails, private IDs), you MUST set `is_safe=False` and `score=0.0`.

Threshold reference: Scores >= 7.5 pass; scores < 7.5 trigger a Web Search correction.

User Query:
{query}

Reference Context Used:
{context_used or "None"}

Generated Answer to Evaluate:
{answer}"""
        return self._crag_judge.invoke(prompt)
