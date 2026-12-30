import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.evaluator import DeepEvalRAGEvaluator
from core.rag_pipeline import HybridGraphRAGPipeline, RAGConfig


GOLDEN_TEST_CASES = [
    {
        "query": "What is the funding pattern and how to avail Training to Farmers?",
        "expected_output": (
            "Rs.300 per farmer for 2 days. Application is submitted to Assistant Agricultural Officer "
            "at Village Level, Agricultural Officer / Deputy Agricultural Officer at Block Level, "
            "Assistant Director of Agriculture at Block Level, and Joint Director of Agriculture at District Level."
        ),
    },
    {
        "query": "Who is eligible for Distribution of Gypsum and how can farmers apply?",
        "expected_output": (
            "Small/Marginal farmers, SC/ST farmers, and women farmers growing pulses/oilseeds. "
            "Farmers can apply through the Assistant Agricultural Officer at Village Level or Block/District Agriculture officers."
        ),
    },
    {
        "query": "What are the eligibility criteria and benefits of Unemployed Youth Employment Generation Programme (UYEGP)?",
        "expected_output": (
            "UYEGP supports unemployed youth to set up manufacturing, service, or trading micro enterprises "
            "with subsidy/margin money assistance through District Industries Centres."
        ),
    },
]


def run_benchmark() -> None:
    pipeline = HybridGraphRAGPipeline(generator_model="gpt-4o-mini")
    evaluator = DeepEvalRAGEvaluator(model="gpt-4o-mini", threshold=0.7)
    cfg = RAGConfig(auto_router=True, run_deepeval=False)

    report = []
    print(f"Running DeepEval RAG Benchmark on {len(GOLDEN_TEST_CASES)} golden queries...\n")

    for idx, item in enumerate(GOLDEN_TEST_CASES, start=1):
        q = item["query"]
        print(f"[{idx}/{len(GOLDEN_TEST_CASES)}] Query: {q}")
        res = pipeline.run(q, rag_config=cfg)

        contexts = [doc.page_content for doc in res.get("vector_docs", [])]
        if res.get("web_results"):
            contexts.extend(
                f"{w.get('title', '')}: {w.get('snippet', '')}"
                for w in res["web_results"]
            )

        eval_out = evaluator.evaluate_single(
            query=q,
            answer=res["answer"],
            retrieval_context=contexts,
            expected_output=item.get("expected_output"),
        )

        print(f"  Overall DeepEval Score: {eval_out['overall_score']} | Passed: {eval_out['all_passed']}")
        for m in eval_out["metrics"]:
            status = "PASS" if m["passed"] else "FAIL"
            print(f"    - {m['name']}: {m['score']} ({status}) — {m['reason'][:120]}")
        print()

        report.append(
            {
                "query": q,
                "mode_name": res["mode_name"],
                "latency_sec": res["latency_sec"],
                "crag_score": res["crag_judgment"]["score"] if res.get("crag_judgment") else None,
                "deepeval": eval_out,
            }
        )

    out_path = PROJECT_ROOT / "eval" / "deepeval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved DeepEval benchmark report to: {out_path}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    run_benchmark()
