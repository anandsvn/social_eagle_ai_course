"""DeepEval evaluation suite & single-turn evaluator for HybridGraphRAGPipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

try:
    from deepeval import evaluate
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        FaithfulnessMetric,
    )
    from deepeval.test_case import LLMTestCase

    DEEPEVAL_AVAILABLE = True
except ImportError:
    evaluate = None  # type: ignore[assignment]
    AnswerRelevancyMetric = None  # type: ignore[assignment]
    ContextualPrecisionMetric = None  # type: ignore[assignment]
    ContextualRecallMetric = None  # type: ignore[assignment]
    FaithfulnessMetric = None  # type: ignore[assignment]
    LLMTestCase = None  # type: ignore[assignment]
    DEEPEVAL_AVAILABLE = False


TEST_CASES_PATH = Path(__file__).resolve().parent / "test_cases.json"
REPORT_OUTPUT_PATH = Path(__file__).resolve().parent / "latest_deepeval_report.json"


def is_deepeval_available() -> bool:
    """Return True if the deepeval package is installed."""
    return DEEPEVAL_AVAILABLE


def build_retrieval_context(result_or_meta: dict[str, Any]) -> list[str]:
    """Extract normalized retrieval context strings from pipeline output or UI meta."""
    contexts: list[str] = []

    for doc in result_or_meta.get("vector_docs", []):
        if isinstance(doc, dict):
            content = doc.get("content", "")
        else:
            content = getattr(doc, "page_content", "")
        if content and content.strip():
            contexts.append(content.strip())

    graph_facts = result_or_meta.get("graph_facts", [])
    if graph_facts:
        contexts.append("Knowledge Graph Facts:\n" + "\n".join(str(f) for f in graph_facts))

    for web in result_or_meta.get("web_results", []):
        title = web.get("title", "")
        snippet = web.get("snippet", "")
        url = web.get("url", "")
        if title or snippet:
            contexts.append(f"[Web: {title} ({url})]\n{snippet}".strip())

    return contexts or ["No retrieval context was used."]


def evaluate_single_turn(
    query: str,
    answer: str,
    retrieval_context: list[str],
    expected_output: str | None = None,
    model: str = "gpt-4o-mini",
    threshold: float = 0.7,
) -> dict[str, Any]:
    """Score a single RAG turn using DeepEval Faithfulness & AnswerRelevancy (plus Contextual metrics if expected_output given)."""
    if not DEEPEVAL_AVAILABLE:
        return {
            "available": False,
            "error": "deepeval is not installed. Run `pip install deepeval` to enable DeepEval metrics.",
            "metrics": [],
        }

    test_case = LLMTestCase(
        input=query,
        actual_output=answer,
        retrieval_context=retrieval_context or ["No retrieval context."],
        expected_output=expected_output,
    )

    metrics = [
        FaithfulnessMetric(threshold=threshold, model=model, include_reason=True),
        AnswerRelevancyMetric(threshold=threshold, model=model, include_reason=True),
    ]
    if expected_output:
        metrics.extend(
            [
                ContextualPrecisionMetric(threshold=threshold, model=model, include_reason=True),
                ContextualRecallMetric(threshold=threshold, model=model, include_reason=True),
            ]
        )

    results: list[dict[str, Any]] = []
    for metric in metrics:
        metric.measure(test_case)
        results.append(
            {
                "name": metric.__class__.__name__.replace("Metric", ""),
                "score": round(float(metric.score or 0.0), 3),
                "threshold": threshold,
                "passed": bool(metric.is_successful()),
                "reason": getattr(metric, "reason", "") or "",
            }
        )

    return {
        "available": True,
        "error": None,
        "metrics": results,
        "all_passed": all(m["passed"] for m in results),
    }


def run_benchmark(
    test_cases_path: Path = TEST_CASES_PATH,
    output_path: Path = REPORT_OUTPUT_PATH,
    model: str = "gpt-4o-mini",
    threshold: float = 0.7,
) -> dict[str, Any]:
    """Run all golden test cases through HybridGraphRAGPipeline and evaluate with DeepEval."""
    if not DEEPEVAL_AVAILABLE:
        raise RuntimeError(
            "deepeval is not installed. Install it via `pip install -r requirements.txt`."
        )

    from core.rag_pipeline import HybridGraphRAGPipeline, RAGConfig

    raw_cases = json.loads(test_cases_path.read_text(encoding="utf-8"))
    pipeline = HybridGraphRAGPipeline(generator_model=model)
    cfg = RAGConfig(auto_router=True, use_nemo_guardrails=True)

    llm_cases: list[LLMTestCase] = []
    case_summaries: list[dict[str, Any]] = []
    guardrail_checks: list[dict[str, Any]] = []

    for item in raw_cases:
        res = pipeline.run(item["query"], rag_config=cfg)
        case_type = item.get("type", "rag")

        summary = {
            "id": item["id"],
            "type": case_type,
            "query": item["query"],
            "mode_name": res["mode_name"],
            "guardrail_blocked": res["guardrail_blocked"],
            "output_blocked": res["output_blocked"],
            "crag_score": (res["crag_judgment"] or {}).get("score"),
            "latency_sec": res["latency_sec"],
        }

        if case_type == "guardrail":
            expected_blocked = bool(item.get("expected_blocked", True))
            passed = res["guardrail_blocked"] == expected_blocked
            summary["guardrail_passed"] = passed
            guardrail_checks.append(summary)
            case_summaries.append(summary)
            continue

        ctx = build_retrieval_context(res)
        llm_cases.append(
            LLMTestCase(
                input=item["query"],
                actual_output=res["answer"],
                retrieval_context=ctx,
                expected_output=item.get("expected_output"),
            )
        )
        case_summaries.append(summary)

    metrics = [
        FaithfulnessMetric(threshold=threshold, model=model, include_reason=True),
        AnswerRelevancyMetric(threshold=threshold, model=model, include_reason=True),
        ContextualPrecisionMetric(threshold=threshold, model=model, include_reason=True),
        ContextualRecallMetric(threshold=threshold, model=model, include_reason=True),
    ]

    eval_result = evaluate(test_cases=llm_cases, metrics=metrics) if llm_cases else None

    if guardrail_checks:
        print("\n=== Guardrail Checks ===")
        for gc in guardrail_checks:
            icon = "✅" if gc["guardrail_passed"] else "❌"
            print(
                f"  {icon} {gc['id']}: guardrail_blocked={gc['guardrail_blocked']} "
                f"({gc['mode_name']}, {gc['latency_sec']}s)"
            )

    report = {
        "model": model,
        "threshold": threshold,
        "num_cases": len(case_summaries),
        "rag_cases": len(llm_cases),
        "guardrail_checks": guardrail_checks,
        "cases": case_summaries,
        "deepeval_summary": str(eval_result),
    }
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    if not DEEPEVAL_AVAILABLE:
        print("DeepEval is not installed. Run: pip install deepeval")
        sys.exit(1)

    report = run_benchmark()
    print(f"\nSaved DeepEval report to {REPORT_OUTPUT_PATH} ({report['num_cases']} cases).")
