import os
# Must be set before importing deepeval
os.environ["DEEPEVAL_RETRY_MAX_ATTEMPTS"] = "5"
os.environ["DEEPEVAL_RETRY_INITIAL_SECONDS"] = "5"

import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# Ensure srfrom dotenv import load_dotenvc/ is importable when running from repo root or src/evals/
SRC_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

load_dotenv(REPO_ROOT / ".env")

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, ErrorConfig
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

from retriever import RETRIEVERS, Retriever_Input

judge = GeminiModel(
    model="gemini-3.1-flash-lite",  # Free tier, fast, supports structured outputs
    api_key=os.getenv("GOOGLE_API_KEY"),
)

TOP_K = 5
TARGET_RETRIEVERS = ["vector_simple", "hybrid_markdown"]
EVAL_LIMIT = int(os.getenv("EVAL_LIMIT", "15"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "1800"))
DATASET_PATH = REPO_ROOT / "tests" / "fastapi_qa_dataset_paths.json"
RESULTS_PATH = REPO_ROOT / "results" / "retriever_deepeval.json"


def _aggregate_scores(result, metric_names: list[str]) -> dict[str, dict[str, float | int | None]]:
    """Compute mean score per metric from a DeepEval EvaluationResult."""
    buckets: dict[str, list[float]] = {name: [] for name in metric_names}
    for test_result in result.test_results:
        for metric in test_result.metrics_data or []:
            if metric.name in buckets and metric.score is not None:
                buckets[metric.name].append(float(metric.score))

    summary: dict[str, dict[str, float | int | None]] = {}
    for name, scores in buckets.items():
        summary[name] = {
            "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
            "num_cases": len(scores),
        }
    return summary


if __name__ == "__main__":
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    eval_subset = dataset[:EVAL_LIMIT]
    all_results: dict = {
        "config": {
            "model": "gemini-3.1-flash-lite",
            "provider": "google-gemini",
            "top_k": TOP_K,
            "num_cases": len(eval_subset),
            "run_async": True,
            "max_concurrent": 1,
            "throttle_value": 20.0,
            "use_cache": True,
        },
        "retrievers": {},
    }

    for retriever_name in TARGET_RETRIEVERS:
        print(f"\n=== Evaluating {retriever_name} (top_k={TOP_K}, n={len(eval_subset)}) ===")
        test_cases = [
            LLMTestCase(
                input=row["question"],
                actual_output="retriever_eval_only",
                expected_output=row["ground_truth"],
                retrieval_context=[
                    c.content[:MAX_CONTEXT_CHARS]
                    for c in RETRIEVERS[retriever_name](
                        Retriever_Input(query=row["question"], top_k=TOP_K)
                    )
                ],
            )
            for row in eval_subset
        ]

        metrics = [
            ContextualRecallMetric(threshold=0.7, model=judge, include_reason=True),
            ContextualPrecisionMetric(threshold=0.7, model=judge, include_reason=True),
        ]

        # Evaluate one metric at a time to reduce request bursts on Gemini free tier.
        metric_results = []
        for i, metric in enumerate(metrics):
            print(f"  -> Metric: {metric.__class__.__name__}")
            metric_results.append(
                evaluate(
                    test_cases=test_cases,
                    metrics=[metric],
                    async_config=AsyncConfig(
                        run_async=True,      # Required for throttle_value to take effect
                        max_concurrent=1,    # Sequential to respect free-tier RPM
                        throttle_value=20.0, # Conservative spacing for Gemini free tier
                    ),
                    cache_config=CacheConfig(use_cache=True),
                    error_config=ErrorConfig(ignore_errors=True),
                )
            )
            if i < len(metrics) - 1:
                time.sleep(60)

        # Merge per-metric results.
        merged = {
            "Contextual Recall": {"scores": [], "errors": 0},
            "Contextual Precision": {"scores": [], "errors": 0},
        }
        for res in metric_results:
            for test_result in res.test_results:
                for metric in test_result.metrics_data or []:
                    if metric.name in merged:
                        if metric.error:
                            merged[metric.name]["errors"] += 1
                        elif metric.score is not None:
                            merged[metric.name]["scores"].append(float(metric.score))

        summary = {
            name: {
                "mean_score": round(sum(v["scores"]) / len(v["scores"]), 4) if v["scores"] else None,
                "num_scored_cases": len(v["scores"]),
                "num_error_cases": v["errors"],
            }
            for name, v in merged.items()
        }
        all_results["retrievers"][retriever_name] = summary

        print(f"\n--- Summary: {retriever_name} ---")
        for metric_name, stats in summary.items():
            print(
                f"  {metric_name}: mean={stats['mean_score']} "
                f"(scored={stats.get('num_scored_cases', stats.get('num_cases', 0))}, errors={stats.get('num_error_cases', 0)})"
            )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved results to {RESULTS_PATH}")
