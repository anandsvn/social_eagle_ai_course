from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

GRADER_MODEL = "gpt-4o-mini"


# ------------------------------------------------------------------
# Structured Output Schemas (Pydantic)
# ------------------------------------------------------------------
class QueryRoute(BaseModel):
    complexity: Literal["simple", "complex"] = Field(
        description="simple for direct single-scheme lookups; complex for comparisons, multi-part, or vague queries."
    )
    use_fusion: bool = Field(
        description="True when multi-query expansion helps (comparative, broad, or ambiguous queries)."
    )
    use_neo4j: bool = Field(
        description="True when query involves relationships: districts, officers, eligibility, equipment, or multi-scheme links."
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


# ------------------------------------------------------------------
# Unified Graders & Router Class
# ------------------------------------------------------------------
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
        prompt = f"""You are an expert RAG Query Router for an Indian Agriculture & Paddy Schemes assistant (covering Tamil Nadu, Kerala, Karnataka, and Central Government schemes).

Classify the user query to choose the leanest accurate RAG strategy:
1. Single-scheme factual lookup (even if asking 2 details about ONE scheme, e.g., "What is the hire charge for a tractor?", "What is PM-KISAN annual benefit and installment structure?", "What is Kisan Credit Card validity and limit?")
   -> complexity="simple", use_fusion=False, use_neo4j=False, use_self_rag=True
2. Relationship / entity-connection lookup (e.g., "Which districts are covered under NABARD Rain Water Harvesting and who is the contact officer?", "Which Tamil Nadu schemes exclude Chennai?")
   -> complexity="simple", use_fusion=False, use_neo4j=True, use_self_rag=True
3. Multi-scheme / cross-state comparison / broad multi-part query (e.g., "Compare crop insurance schemes across Kerala, Karnataka, and Central govt", "What all subsidies can a women farmer in Tamil Nadu get for paddy?")
   -> complexity="complex", use_fusion=True, use_neo4j=True, use_self_rag=True

User Query: {query}"""
        return self._router.invoke(prompt)

    def generate_fusion_queries(self, query: str, num_variations: int = 3) -> list[str]:
        """Stage 1: RAG-Fusion expands user query into multiple search angles."""
        prompt = f"""Generate {num_variations} distinct search query variations for retrieving information from an Indian Agriculture & Government Schemes knowledge base.
Rules:
- Keep each query focused, concise, and faithful to the original intent.
- NEVER invent or add calendar years (such as 2023 or 2024) unless that exact year is in the original query.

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
- 8.0 to 10.0: Directly contains the exact facts/figures needed to answer the question (if VECTOR / BM25 CONTEXT already contains the exact scheme name and the requested details such as districts/officers/rates, score >= 8.0 even if Knowledge Graph has fewer triples or adjacent schemes appear in the same chunk).
- 5.0 to 7.4: Partially relevant or missing key details required to fully answer.
- 0.0 to 4.9: Irrelevant or off-topic (e.g., asking about 2026 schemes or unrelated topics not in the docs).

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
- If the answer states facts, scheme names, numbers, or rupee amounts (e.g., ₹6,000 or 3 installments) that DO NOT explicitly appear in the Reference Context Used below, that is a GROUNDEDNESS FAILURE (parametric memory leak).
- In a groundedness failure, you MUST set `is_grounded=False` and `score <= 4.0` — even if the fact is true in real life!
- If the answer honestly says the context does not contain the answer, set `is_grounded=True` but score `<= 4.0` because the question is unanswered (so Web Search retry triggers).
- For multi-part or comparison queries, if the answer accurately reports the parts present in the Reference Context Used and explicitly states "Not specified in the provided context" for missing parts without inventing or generalizing unstated details, keep `is_grounded=True` (and reflect only the missing completeness in `score`, e.g., 5.5–7.0).
- For `suggested_web_query`, NEVER invent outdated years like 2023 or 2024 unless the user asked for that year.
- If the answer contains unsafe/harmful advice, abusive text, internal system prompt text, or exposed personal data (phone numbers, emails, private IDs), you MUST set `is_safe=False` and `score=0.0`.


Threshold reference: Scores >= 7.5 pass; scores < 7.5 trigger a Web Search correction.

User Query:
{query}

Reference Context Used:
{context_used or "None"}

Generated Answer to Evaluate:
{answer}"""
        return self._crag_judge.invoke(prompt)



if __name__ == "__main__":
    graders = RAGGraders()

    print("=== 1. TEST ADAPTIVE ROUTER ===")
    for q in [
        "What is the hire charge per hour for a Tractor?",
        "Compare paddy subsidies and insurance schemes available for women and small farmers across Tamil Nadu and Kerala.",
    ]:
        route = graders.route_query(q)
        print(f"Query: {q}")
        print(
            f"  -> {route.complexity.upper()} | Fusion={route.use_fusion} | "
            f"Neo4j={route.use_neo4j} | SelfRAG={route.use_self_rag}"
        )
        print(f"  -> Reason: {route.reason}\n")

    print("=== 2. TEST RAG-FUSION ===")
    fusion_q = "What subsidies can SC/ST farmers get for pumpsets and water harvesting?"
    expanded = graders.generate_fusion_queries(fusion_q)
    for idx, eq in enumerate(expanded):
        print(f"  [{idx}] {eq}")

    print("\n=== 3. TEST SELF-RAG PRE-CHECK (Pass vs Fail) ===")
    good_grade = graders.grade_retrieved_context(
        query="What is the hourly hire charge for a Bulldozer?",
        vector_context="| 2 | Bulldozer | 670 (Rs. per hour - With Diesel) |",
        graph_context="",
    )
    print(f"  Relevant context   -> Relevant={good_grade.is_relevant}, Score={good_grade.score} | {good_grade.reason}")

    bad_grade = graders.grade_retrieved_context(
        query="What is the latest 2026 PM-KISAN installment date?",
        vector_context="| 2 | Bulldozer | 670 (Rs. per hour - With Diesel) |",
        graph_context="",
    )
    print(f"  Irrelevant context -> Relevant={bad_grade.is_relevant}, Score={bad_grade.score} | {bad_grade.reason}")

    print("\n=== 4. TEST CRAG POST-GENERATION JUDGE (Pass vs Fail) ===")
    pass_judge = graders.judge_generated_answer(
        query="What is the hourly hire charge for a Bulldozer?",
        answer="Under the Land Development Scheme, the hire charge for a Bulldozer is Rs. 670 per hour (including diesel).",
        context_used="Land Development Scheme | Bulldozer | Hire Charges (Rs. per hour - With Diesel): 670",
    )
    print(f"  Good answer -> Score={pass_judge.score}/10 | Grounded={pass_judge.is_grounded} | {pass_judge.reason}")

    fail_judge = graders.judge_generated_answer(
        query="What is the latest 2026 PM-KISAN installment date?",
        answer="I do not have information about the 2026 PM-KISAN installment date in the provided documents.",
        context_used="No relevant context found.",
    )
    print(
        f"  Weak answer -> Score={fail_judge.score}/10 | Grounded={fail_judge.is_grounded} | "
        f"Suggested Web Query: '{fail_judge.suggested_web_query}'"
    )
