"""Tests for Group 125 Member 4 frontend server, proxy, and evaluation harness."""

from __future__ import annotations

import json
from typing import Any, Optional

from fastapi.testclient import TestClient

import evaluate_rag
import frontend_server


def test_frontend_static_assets_served() -> None:
    client = TestClient(frontend_server.create_frontend_app())

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "Self-Corrective Agentic RAG" in html_resp.text

    css_resp = client.get("/styles.css")
    assert css_resp.status_code == 200
    assert "--primary" in css_resp.text

    js_resp = client.get("/app.js")
    assert js_resp.status_code == 200
    assert "/ask" in js_resp.text
    assert "/ask/stream" in js_resp.text
    assert "upload-input" in html_resp.text


def test_frontend_api_proxy_routes() -> None:
    calls: list[tuple[str, str, Optional[bytes]]] = []

    def fake_forwarder(method: str, url: str, body: Optional[bytes]) -> tuple[int, dict[str, Any]]:
        calls.append((method, url, body))
        if url.endswith("/health"):
            return 200, {"status": "ok", "chunks_loaded": 4164, "llm_provider": "local"}
        payload = json.loads((body or b"{}").decode("utf-8"))
        return 200, {
            "question": payload.get("question", ""),
            "status": "answered",
            "answer": "Verified test answer.",
            "confidence": "High",
            "confidence_rationale": "Test rationale.",
            "citations": [],
            "audit_log": {
                "original_query": payload.get("question", ""),
                "queries": [],
                "chunk_grades": [],
                "retries_used": 0,
                "max_retries": 2,
                "state_transitions": [],
                "verification": {"passed": True, "claims": [], "unsupported_claims": [], "summary": "OK"},
                "latency_ms": 5.0,
                "model_info": {},
            },
        }

    client = TestClient(
        frontend_server.create_frontend_app(
            backend_url="http://127.0.0.1:8000",
            forwarder=fake_forwarder,
        )
    )

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["chunks_loaded"] == 4164

    ask = client.post("/api/ask", json={"question": "What is imported inflation?", "top_k": 5, "max_retries": 2})
    assert ask.status_code == 200
    assert ask.json()["status"] == "answered"
    assert len(calls) == 2


def test_frontend_upload_proxy_preserves_multipart_and_session(monkeypatch) -> None:
    forwarded: list[tuple[str, str, str, bytes]] = []

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b'{"session_id":"0123456789abcdef0123456789abcdef","new_chunks":1,"total_uploaded_chunks":1,"issues":[]}'

    def fake_open(method: str, url: str, body: bytes, content_type: str):
        forwarded.append((method, url, content_type, body))
        return FakeResponse()

    monkeypatch.setattr(frontend_server, "_open_raw_forwarder", fake_open)
    client = TestClient(frontend_server.create_frontend_app())
    response = client.post(
        "/api/uploads?session_id=0123456789abcdef0123456789abcdef",
        files=[("files", ("brief.txt", b"finance", "text/plain"))],
    )

    assert response.status_code == 200
    assert forwarded[0][0] == "POST"
    assert forwarded[0][1].endswith("?session_id=0123456789abcdef0123456789abcdef")
    assert "multipart/form-data; boundary=" in forwarded[0][2]
    assert b"brief.txt" in forwarded[0][3]


def test_audit_csv_and_pdf_downloads() -> None:
    import csv
    import io
    import json
    import pymupdf

    client = TestClient(frontend_server.create_frontend_app())
    payload = [{
        "question": "What about <inflation>?",
        "status": "insufficient_evidence",
        "answer": "Insufficient evidence.",
        "confidence": "Low",
        "confidence_rationale": "No supporting evidence.",
        "audit_log": {
            "original_query": "What about <inflation>?",
            "max_retries": 2, "retries_used": 1, "latency_ms": 50,
            "queries": [{"round": 1, "query": "Compare inflation rates", "is_rewrite": True}],
            "verification": {"passed": False, "summary": "No supported claims."},
        },
    }]
    result = client.post("/api/audit/csv", json=payload)
    assert result.status_code == 200
    assert result.headers["content-disposition"].endswith('.csv"')
    rows = list(csv.DictReader(io.StringIO(result.content.decode("utf-8-sig"))))
    assert rows[0]["event"] == "Response"
    assert json.loads(rows[0]["details"])["question"] == payload[0]["question"]
    assert rows[2]["round"] == "1"
    result = client.post("/api/audit/pdf", json=payload)
    assert result.status_code == 200
    assert result.headers["content-type"] == "application/pdf"
    with pymupdf.open(stream=result.content, filetype="pdf") as document:
        rendered = " ".join(page.get_text(flags=pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES) for page in document)
    assert "What about <inflation>?" in rendered
    assert "Compare inflation rates" in rendered
    assert "No supported claims." in rendered
    assert client.post("/api/audit/pdf", json=[]).status_code == 422


def test_evaluation_harness_runs_on_real_index() -> None:
    subset = [
        evaluate_rag.DEFAULT_EVAL_CASES[0],  # supported FIN-01
        evaluate_rag.DEFAULT_EVAL_CASES[4],  # out-of-corpus OOC-01
    ]
    report = evaluate_rag.run_evaluation(cases=subset, top_k=3, max_retries=2)
    assert report["summary"]["total_cases"] == 2
    assert report["summary"]["status_accuracy"] == 1.0
    assert report["summary"]["citation_match_rate"] == 1.0
    assert report["summary"]["verification_pass_rate"] == 1.0
