"""Tests for Group 125 Member 3 Self-Corrective Agentic RAG workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi.testclient import TestClient
import pytest
import json

import backend_api
from ingestion_retrieval import Retriever
from rag_config import RAGConfig
from rag_llm import LocalHeuristicBackend, verify_claims_against_passages
from rag_schemas import VerificationOutcome
from rag_workflow import SelfCorrectiveRAG


INDEX_PATH = Path(__file__).resolve().parent.parent / "indexes" / "finance-approved.zip"


@pytest.fixture(scope="module")
def real_retriever() -> Retriever:
    """Load the prebuilt FAISS index once for all real-index tests."""
    return Retriever(INDEX_PATH)


class TrackingRetriever:
    """Deterministic test double that tracks queries and returns scripted passages."""

    def __init__(self, responses_by_query: dict[str, list[dict[str, Any]]]) -> None:
        self.responses_by_query = responses_by_query
        self.calls: list[tuple[str, int]] = []

    def search(self, question: str, k: int = 5) -> list[dict[str, Any]]:
        self.calls.append((question, k))
        return list(self.responses_by_query.get(question, []))[:k]


class ScriptedLLM(LocalHeuristicBackend):
    """Deterministic test double allowing controlled overrides of rewrite/generate."""

    def __init__(
        self,
        config: RAGConfig,
        *,
        scripted_rewrite: tuple[str, str] | None = None,
        scripted_answer: str | None = None,
    ) -> None:
        super().__init__(config)
        self.scripted_rewrite = scripted_rewrite
        self.scripted_answer = scripted_answer
        self.graded_questions: list[str] = []
        self.generated_for_question: str | None = None

    @property
    def provider_name(self) -> str:
        return "test-double"

    @property
    def model_name(self) -> str:
        return "scripted-double-v1"

    def grade_passage(
        self, question: str, passage: dict[str, Any]
    ) -> tuple[Literal["Relevant", "Irrelevant"], str]:
        self.graded_questions.append(question)
        return super().grade_passage(question, passage)

    def rewrite_query(
        self,
        original_question: str,
        attempt: int,
        previous_queries: list[str],
        feedback: str,
    ) -> tuple[str, str]:
        if self.scripted_rewrite is not None:
            return self.scripted_rewrite
        return super().rewrite_query(original_question, attempt, previous_queries, feedback)

    def generate_answer(
        self, original_question: str, relevant_passages: list[dict[str, Any]]
    ) -> str:
        self.generated_for_question = original_question
        if self.scripted_answer is not None:
            return self.scripted_answer
        return super().generate_answer(original_question, relevant_passages)

    def verify_claims(
        self,
        original_question: str,
        draft_answer: str,
        relevant_passages: list[dict[str, Any]],
    ) -> VerificationOutcome:
        return verify_claims_against_passages(draft_answer, relevant_passages)


# ---------------------------------------------------------------------------
# 1. Real FAISS Index: Supported Finance Question
# ---------------------------------------------------------------------------
def test_real_index_supported_finance_question(real_retriever: Retriever) -> None:
    config = RAGConfig(index_path=INDEX_PATH, top_k=5, max_retries=2)
    rag = SelfCorrectiveRAG(config=config, retriever=real_retriever)

    question = (
        "How did the drivers of imported inflation shift from the COVID-19 pandemic "
        "to the West Asia conflict?"
    )
    response = rag.run(question)

    assert response.status == "answered"
    assert response.confidence in ("High", "Medium")
    assert len(response.citations) >= 1
    assert any(c.filename == "Shifting Drivers of Imported Inflation.pdf" for c in response.citations)
    assert any(c.page_number is not None for c in response.citations)
    assert "disruption in global supply chains" in response.answer
    assert "higher crude oil prices" in response.answer
    assert "per of Agriculture" not in response.answer
    assert "to the ARTICLE West Asia" not in response.answer
    assert response.audit_log.original_query == question
    assert response.audit_log.retries_used == 0
    assert response.audit_log.verification.passed is True
    states = [t.to_state for t in response.audit_log.state_transitions]
    assert states == ["RETRIEVE", "GRADE", "SUFFICIENT_EVIDENCE", "GENERATE", "VERIFY", "COMPLETED"]


# ---------------------------------------------------------------------------
# 2. Deterministic Test Double: Query Rewriting Improves Retrieval & Stops Early
# ---------------------------------------------------------------------------
def test_rewrite_improves_retrieval_and_stops_early() -> None:
    original_q = "What was the RBI policy repo rate cut?"
    rewritten_q = "Reserve Bank of India central bank policy repo rate basis points"

    irrelevant_hit = {
        "chunk_id": "DOC-IRR:1:1",
        "document_id": "DOC-IRR",
        "filename": "unrelated.txt",
        "document_title": "Equity Market Summary",
        "page_number": None,
        "source_url": "",
        "score": 0.32,
        "text": "Equity trading volume reached eight million shares on the exchange.",
    }
    relevant_hit = {
        "chunk_id": "DOC-POL:2:1",
        "document_id": "DOC-POL",
        "filename": "01_RBI_Monetary_Policy.txt",
        "document_title": "RBI Monetary Policy",
        "page_number": None,
        "source_url": "https://www.rbi.org.in/",
        "score": 0.78,
        "text": "The Reserve Bank of India (RBI) reduced the policy repo rate by 25 basis points in FY26.",
    }

    retriever = TrackingRetriever(
        {
            original_q: [irrelevant_hit],
            rewritten_q: [relevant_hit],
        }
    )
    config = RAGConfig(index_path=INDEX_PATH, top_k=3, max_retries=3)
    llm = ScriptedLLM(
        config,
        scripted_rewrite=(rewritten_q, "Expanded RBI acronym and added policy repo rate terms."),
    )
    rag = SelfCorrectiveRAG(config=config, retriever=retriever, llm=llm)

    response = rag.run(original_q)

    assert response.status == "answered"
    assert response.audit_log.retries_used == 1  # Stopped early before max_retries=3
    assert [q.query for q in response.audit_log.queries] == [original_q, rewritten_q]
    assert response.audit_log.queries[1].is_rewrite is True
    # Original question must remain the question graded and answered
    assert all(q == original_q for q in llm.graded_questions)
    assert llm.generated_for_question == original_q
    assert len(retriever.calls) == 2
    assert "25 basis points" in response.answer
    states = [t.to_state for t in response.audit_log.state_transitions]
    assert states == [
        "RETRIEVE",
        "GRADE",
        "REWRITE",
        "RETRIEVE",
        "GRADE",
        "SUFFICIENT_EVIDENCE",
        "GENERATE",
        "VERIFY",
        "COMPLETED",
    ]


# ---------------------------------------------------------------------------
# 3. Real FAISS Index: Unsupported Question Reaches Insufficient-Evidence Fallback
# ---------------------------------------------------------------------------
def test_real_index_unsupported_question_reaches_fallback(real_retriever: Retriever) -> None:
    config = RAGConfig(index_path=INDEX_PATH, top_k=3, max_retries=2)
    rag = SelfCorrectiveRAG(config=config, retriever=real_retriever)

    question = "What was SpaceX Starship orbital payload mass in kilograms during Q4 2026?"
    response = rag.run(question)

    assert response.status == "insufficient_evidence"
    assert response.confidence == "Low"
    assert response.citations == []
    assert response.audit_log.retries_used == 2
    assert len(response.audit_log.queries) == 3  # 1 original + 2 rewrites
    assert all(g.grade == "Irrelevant" for g in response.audit_log.chunk_grades)
    states = [t.to_state for t in response.audit_log.state_transitions]
    assert "EXHAUSTED_RETRIES" in states
    assert "FALLBACK" in states
    assert states[-1] == "COMPLETED"


# ---------------------------------------------------------------------------
# 4. Deterministic Test Double: Verifier Catches Unsupported Numerical Claim
# ---------------------------------------------------------------------------
def test_verifier_catches_unsupported_numerical_claim() -> None:
    question = "What was India's imported inflation in June 2026?"
    passage = {
        "chunk_id": "PDF-011:5:1",
        "document_id": "PDF-011",
        "filename": "Shifting Drivers of Imported Inflation.pdf",
        "document_title": "Shifting Drivers of Imported Inflation",
        "page_number": 5,
        "source_url": "https://www.rbi.org.in/Scripts/BS_ViewBulletin.aspx?Id=24588",
        "score": 0.82,
        "text": "The imported inflation climbed to 15.3 per cent in June 2026; by October 2026 it moderated to 11.9 per cent.",
    }
    retriever = TrackingRetriever({question: [passage]})
    config = RAGConfig(index_path=INDEX_PATH, top_k=2, max_retries=2)

    # Scripted generator hallucinates 28.4 per cent instead of 15.3 per cent
    hallucinated_draft = (
        "Imported inflation in India surged to 28.4 per cent in June 2026 "
        "[Shifting Drivers of Imported Inflation.pdf, p. 5]."
    )
    llm = ScriptedLLM(config, scripted_answer=hallucinated_draft)
    rag = SelfCorrectiveRAG(config=config, retriever=retriever, llm=llm)

    response = rag.run(question)

    assert response.status == "insufficient_evidence"
    assert response.confidence == "Low"
    assert "28.4" not in response.answer
    assert response.audit_log.verification.passed is False
    assert len(response.audit_log.verification.unsupported_claims) == 1
    assert "28.4" in response.audit_log.verification.claims[0].checked_figures
    assert response.audit_log.verification.claims[0].status == "unsupported"


# ---------------------------------------------------------------------------
# 5. Config & API Integration Checks
# ---------------------------------------------------------------------------
def test_retry_limit_validation() -> None:
    with pytest.raises(ValueError, match="between 1 and 3"):
        RAGConfig(max_retries=0)
    with pytest.raises(ValueError, match="between 1 and 3"):
        RAGConfig(max_retries=4)
    for valid in (1, 2, 3):
        cfg = RAGConfig(max_retries=valid)
        assert cfg.max_retries == valid


def test_fastapi_endpoints_with_real_retriever(real_retriever: Retriever) -> None:
    config = RAGConfig(index_path=INDEX_PATH, top_k=3, max_retries=2)
    backend_api._pipeline = SelfCorrectiveRAG(config=config, retriever=real_retriever)
    client = TestClient(backend_api.app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["chunks_loaded"] == len(real_retriever.records)


def test_upload_endpoint_accepts_supported_file_and_rejects_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    indexed_sessions: list[str] = []

    def fake_index_uploads(session_id: str, uploads: list[tuple[str, bytes]], pipeline: object) -> tuple[int, list[str]]:
        indexed_sessions.append(session_id)
        backend_api._upload_sessions[session_id] = {
            "records": [{"chunk_id": f"{session_id}:1", "text": "test"}],
            "index": object(),
        }
        assert uploads == [("report.txt", b"Finance report")]
        return 1, []

    monkeypatch.setattr(backend_api, "get_pipeline", lambda: object())
    monkeypatch.setattr(backend_api, "_index_uploads", fake_index_uploads)
    client = TestClient(backend_api.app)

    rejected = client.post("/uploads", files=[("files", ("payload.exe", b"bad", "application/octet-stream"))])
    assert rejected.status_code == 415

    uploaded = client.post("/uploads", files=[("files", ("report.txt", b"Finance report", "text/plain"))])
    assert uploaded.status_code == 200
    result = uploaded.json()
    assert result["new_chunks"] == 1
    assert result["total_uploaded_chunks"] == 1
    assert result["session_id"] == indexed_sessions[0]
    client.delete(f"/uploads/{result['session_id']}")
    assert result["session_id"] not in backend_api._upload_sessions


def test_stream_endpoint_emits_transitions_and_final_response(real_retriever: Retriever) -> None:
    config = RAGConfig(index_path=INDEX_PATH, top_k=3, max_retries=1)
    backend_api._pipeline = SelfCorrectiveRAG(config=config, retriever=real_retriever)
    client = TestClient(backend_api.app)

    response = client.post(
        "/ask/stream",
        json={"question": "How did imported inflation change from COVID-19 to the West Asia conflict?"},
    )
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert any(event["type"] == "transition" for event in events)
    assert events[-1]["type"] == "result"
    assert events[-1]["data"]["audit_log"]["state_transitions"]

    ask_resp = client.post(
        "/ask",
        json={
            "question": "How did the drivers of imported inflation shift from the COVID-19 pandemic to the West Asia conflict?",
            "top_k": 3,
            "max_retries": 1,
        },
    )
    assert ask_resp.status_code == 200
    payload = ask_resp.json()
    assert payload["status"] == "answered"
    assert payload["audit_log"]["max_retries"] == 1
    assert len(payload["citations"]) >= 1
