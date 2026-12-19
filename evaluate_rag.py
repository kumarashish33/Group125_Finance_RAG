"""End-to-end evaluation harness for Group 125 (Member 4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any

from rag_config import RAGConfig
from rag_workflow import SelfCorrectiveRAG


DEFAULT_EVAL_CASES: list[dict[str, Any]] = [
    {
        "id": "FIN-01",
        "question": "How did the drivers of imported inflation shift from the COVID-19 pandemic to the West Asia conflict?",
        "expect_answered": True,
        "expected_doc_id": "PDF-011",
    },
    {
        "id": "FIN-02",
        "question": "What was the RBI policy repo rate or monetary policy stance in 2025-26?",
        "expect_answered": True,
        "expected_doc_id": None,
    },
    {
        "id": "FIN-03",
        "question": "What are SEBI investor protection and grievance redressal mechanisms?",
        "expect_answered": True,
        "expected_doc_id": "TXT-002",
    },
    {
        "id": "FIN-04",
        "question": "How did the NBFC sector perform during 2025-26?",
        "expect_answered": True,
        "expected_doc_id": "PDF-010",
    },
    {
        "id": "OOC-01",
        "question": "What was SpaceX Starship orbital payload mass in kilograms during Q4 2026?",
        "expect_answered": False,
        "expected_doc_id": None,
    },
    {
        "id": "OOC-02",
        "question": "What was Tesla Cybertruck quarterly battery yield in gigawatt hours in 2026?",
        "expect_answered": False,
        "expected_doc_id": None,
    },
]


def run_evaluation(
    cases: list[dict[str, Any]] | None = None,
    top_k: int = 5,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Run all evaluation cases against a single shared SelfCorrectiveRAG instance."""
    eval_cases = cases or DEFAULT_EVAL_CASES
    rag = SelfCorrectiveRAG(RAGConfig.from_env())

    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    retries_list: list[int] = []
    expected_match_count = 0
    citation_hits = 0
    answered_cases = 0
    verification_passes = 0

    for case in eval_cases:
        resp = rag.run(case["question"], top_k=top_k, max_retries=max_retries)
        is_answered = resp.status == "answered"
        matched_expectation = is_answered == bool(case["expect_answered"])
        if matched_expectation:
            expected_match_count += 1

        doc_ids = {c.document_id for c in resp.citations}
        expected_doc = case.get("expected_doc_id")
        doc_matched = (expected_doc is None) or (expected_doc in doc_ids)

        if case["expect_answered"]:
            answered_cases += 1
            if resp.citations and doc_matched:
                citation_hits += 1
            if resp.audit_log.verification.passed:
                verification_passes += 1

        latencies.append(resp.audit_log.latency_ms)
        retries_list.append(resp.audit_log.retries_used)

        results.append(
            {
                "id": case["id"],
                "expect_answered": case["expect_answered"],
                "actual_status": resp.status,
                "matched_expectation": matched_expectation,
                "confidence": resp.confidence,
                "retries_used": resp.audit_log.retries_used,
                "citations_count": len(resp.citations),
                "cited_docs": sorted(doc_ids),
                "expected_doc_matched": doc_matched,
                "verification_passed": resp.audit_log.verification.passed,
                "latency_ms": resp.audit_log.latency_ms,
            }
        )

    sorted_lat = sorted(latencies)
    p95_idx = max(0, min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)) - 1))

    summary = {
        "total_cases": len(eval_cases),
        "status_accuracy": round(expected_match_count / max(1, len(eval_cases)), 3),
        "citation_match_rate": round(citation_hits / max(1, answered_cases), 3),
        "verification_pass_rate": round(verification_passes / max(1, answered_cases), 3),
        "mean_retries": round(statistics.mean(retries_list), 2) if retries_list else 0.0,
        "p50_latency_ms": round(statistics.median(sorted_lat), 2) if sorted_lat else 0.0,
        "p95_latency_ms": round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0,
    }
    return {"summary": summary, "cases": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Group 125 Member 4 RAG evaluation.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    report = run_evaluation(top_k=args.top_k, max_retries=args.max_retries)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
