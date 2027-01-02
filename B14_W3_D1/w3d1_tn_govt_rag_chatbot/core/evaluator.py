import os
from pathlib import Path
from typing import Any

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from dotenv import load_dotenv
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class DeepEvalRAGEvaluator:
    """Evaluates RAG responses using DeepEval Faithfulness, AnswerRelevancy, and ContextualRelevancy."""

    def __init__(self, model: str = "gpt-4o-mini", threshold: float = 0.7) -> None:
        self.model = model
        self.threshold = threshold

    def evaluate_single(
        self,
        query: str,
        answer: str,
        retrieval_context: list[str],
        expected_output: str | None = None,
    ) -> dict[str, Any]:
        """Score a single RAG turn with DeepEval metrics and return structured results."""
        clean_contexts = [c.strip() for c in retrieval_context if c and c.strip()]
        test_case = LLMTestCase(
            input=query,
            actual_output=answer,
            expected_output=expected_output,
            retrieval_context=clean_contexts or ["No local context retrieved."],
        )

        metrics = [
            AnswerRelevancyMetric(
                threshold=self.threshold,
                model=self.model,
                include_reason=True,
            ),
        ]
        if clean_contexts:
            metrics.extend(
                [
                    FaithfulnessMetric(
                        threshold=self.threshold,
                        model=self.model,
                        include_reason=True,
                    ),
                    ContextualRelevancyMetric(
                        threshold=self.threshold,
                        model=self.model,
                        include_reason=True,
                    ),
                ]
            )
            if expected_output:
                metrics.extend(
                    [
                        ContextualPrecisionMetric(
                            threshold=self.threshold,
                            model=self.model,
                            include_reason=True,
                        ),
                        ContextualRecallMetric(
                            threshold=self.threshold,
                            model=self.model,
                            include_reason=True,
                        ),
                    ]
                )

        metric_results: list[dict[str, Any]] = []
        scores: list[float] = []
        all_passed = True

        for metric in metrics:
            try:
                metric.measure(test_case)
                score = round(float(metric.score or 0.0), 3)
                passed = bool(metric.is_successful())
                reason = str(getattr(metric, "reason", "") or "")
            except Exception as exc:
                score = 0.0
                passed = False
                reason = f"Metric error: {exc}"

            scores.append(score)
            if not passed:
                all_passed = False

            metric_results.append(
                {
                    "name": metric.__class__.__name__.replace("Metric", ""),
                    "score": score,
                    "threshold": self.threshold,
                    "passed": passed,
                    "reason": reason,
                }
            )

        overall = round(sum(scores) / len(scores), 3) if scores else 0.0
        return {
            "overall_score": overall,
            "all_passed": all_passed,
            "metrics": metric_results,
        }
