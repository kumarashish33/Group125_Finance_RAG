"""Runnable FastAPI & CLI backend entry point for Member 3 Self-Corrective Agentic RAG."""

from __future__ import annotations

import argparse
import asyncio
import csv
from contextlib import asynccontextmanager
import json
import re
import tempfile
import threading
from typing import Optional
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from ingestion_retrieval import ingest
from rag_config import RAGConfig
from rag_schemas import RAGRequest, RAGResponse
from rag_workflow import SelfCorrectiveRAG


_pipeline: Optional[SelfCorrectiveRAG] = None
_upload_sessions: dict[str, dict[str, object]] = {}
_upload_lock = threading.Lock()
_ALLOWED_UPLOAD_SUFFIXES = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}
_MAX_UPLOAD_FILES = 10
_MAX_UPLOAD_FILE_BYTES = 20 * 1024 * 1024
_MAX_UPLOAD_TOTAL_BYTES = 50 * 1024 * 1024
_MAX_UPLOAD_SESSION_BYTES = 100 * 1024 * 1024


class SessionRetriever:
    """Merge a session's uploaded FAISS index with the approved corpus index."""

    def __init__(self, base: object, records: list[dict[str, object]], index: object, question: str) -> None:
        self.base = base
        self.records = records
        self.index = index
        query = question.casefold()
        named = {i for i, record in enumerate(records)
                 if re.search(r"(?<![\w.-])" + re.escape(str(record["filename"]).casefold()) + r"(?![\w.-])", query)}
        chart = {i for i, record in enumerate(records)
                 if Path(str(record["filename"])).suffix.lower() in {".png", ".jpg", ".jpeg"}
                 and (re.search(r"\b(?:uploaded|this)\s+(?:image|chart)\b", query)
                      or ("cpi" in query and "year-on-year" in query
                          and "consumer price index inflation" in str(record["text"]).casefold()
                          and "year-on-year" in str(record["text"]).casefold()))}
        self.scoped_positions = named or chart

    def search(self, question: str, k: int = 5) -> list[dict[str, object]]:
        hits = [] if self.scoped_positions else self.base.search(question, k=k)  # type: ignore[attr-defined]
        if self.records:
            vector = self.base.model.encode([question], normalize_embeddings=True)  # type: ignore[attr-defined]
            count = len(self.records) if self.scoped_positions else min(k, len(self.records))
            scores, positions = self.index.search(vector, count)  # type: ignore[attr-defined]
            hits.extend(
                dict(self.records[position], score=float(score))
                for score, position in zip(scores[0], positions[0])
                if position >= 0 and (not self.scoped_positions or position in self.scoped_positions)
            )
        unique = {hit["chunk_id"]: hit for hit in hits}
        return sorted(unique.values(), key=lambda hit: float(hit.get("score", 0.0)), reverse=True)[:k]


def _session_retriever(session_id: Optional[str], base: object, question: str) -> object:
    if not session_id:
        return base
    with _upload_lock:
        session = _upload_sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Upload session not found; upload the files again.")
    return SessionRetriever(base, session["records"], session["index"], question)


def _index_uploads(
    session_id: str,
    uploads: list[tuple[str, bytes]],
    pipeline: SelfCorrectiveRAG,
) -> tuple[int, list[str]]:
    import faiss
    import numpy as np

    base_retriever = pipeline.retriever
    with _upload_lock:
        prior_session = _upload_sessions.get(session_id, {})
        existing = list(prior_session.get("records", []))
        existing_bytes = int(prior_session.get("bytes", 0))
    new_bytes = sum(len(content) for _, content in uploads)
    if existing_bytes + new_bytes > _MAX_UPLOAD_SESSION_BYTES:
        raise HTTPException(status_code=413, detail="Upload session exceeds the 100 MiB cumulative limit.")

    records: list[dict[str, object]] = []
    issues: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="g125-upload-") as temporary_dir:
        root = Path(temporary_dir)
        manifest_path = root / "manifest.csv"
        with manifest_path.open("w", encoding="utf-8", newline="") as manifest_stream:
            writer = csv.DictWriter(
                manifest_stream,
                fieldnames=["path", "document_id", "use", "verification_status", "document_title"],
            )
            writer.writeheader()
            for original_name, content in uploads:
                safe_name = Path(original_name).name
                suffix = Path(safe_name).suffix.lower()
                stored_name = f"{uuid.uuid4().hex}_{safe_name}"
                (root / stored_name).write_bytes(content)
                writer.writerow({
                    "path": stored_name,
                    "document_id": f"UP-{session_id[:8]}-{uuid.uuid4().hex[:12]}",
                    "use": "test",
                    "verification_status": "uploaded_unverified",
                    "document_title": safe_name,
                })
        records, issues = ingest(
            root, manifest_path, "test", base_retriever.model.tokenizer,
        )
        for record in records:
            record["filename"] = record.get("document_title", record["filename"])

    all_records = existing + records
    if not all_records:
        message = "No searchable text was extracted from these files."
        if issues:
            message += " " + str(issues[0]["issue"])
        raise HTTPException(status_code=422, detail=message)
    vectors = base_retriever.model.encode(
        [str(record["text"]) for record in all_records], normalize_embeddings=True,
    )
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.asarray(vectors, dtype=np.float32))
    with _upload_lock:
        _upload_sessions[session_id] = {
            "records": all_records,
            "index": index,
            "bytes": existing_bytes + new_bytes,
        }
    return len(records), [str(issue.get("path", issue.get("issue", "ingestion issue"))) for issue in issues]


def get_pipeline() -> SelfCorrectiveRAG:
    """Lazily initialize and reuse a single SelfCorrectiveRAG instance (loads FAISS index once)."""
    global _pipeline
    if _pipeline is None:
        config = RAGConfig.from_env()
        _pipeline = SelfCorrectiveRAG(config=config)
    return _pipeline


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="Group 125 Self-Corrective Agentic RAG API",
    description="Member 3 backend API for Finance & Investment Research QA.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, object]:
    """Readiness check reporting loaded index chunks and active configuration."""
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "index_path": str(pipeline.config.index_path),
        "chunks_loaded": len(pipeline.retriever.records),
        "llm_provider": pipeline.llm.provider_name,
        "llm_model": pipeline.llm.model_name,
        "default_top_k": pipeline.config.top_k,
        "default_max_retries": pipeline.config.max_retries,
    }


@app.post("/ask", response_model=RAGResponse)
def ask(request: RAGRequest) -> RAGResponse:
    """Run the Self-Corrective Agentic RAG workflow for a user question."""
    pipeline = get_pipeline()
    try:
        return pipeline.run(
            question=request.question,
            top_k=request.top_k,
            max_retries=request.max_retries,
            retriever=_session_retriever(request.upload_session_id, pipeline.retriever, request.question),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/uploads")
async def upload_documents(files: list[UploadFile] = File(...), session_id: Optional[str] = None) -> dict[str, object]:
    """Index a bounded set of supported files into an isolated in-memory session index."""
    if not files or len(files) > _MAX_UPLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {_MAX_UPLOAD_FILES} files per request.")
    session_id = session_id or uuid.uuid4().hex
    if not re.fullmatch(r"[a-f0-9]{32}", session_id):
        raise HTTPException(status_code=400, detail="Invalid upload session ID.")

    uploads: list[tuple[str, bytes]] = []
    total_bytes = 0
    for uploaded in files:
        name = Path(uploaded.filename or "").name
        if not name or Path(name).suffix.lower() not in _ALLOWED_UPLOAD_SUFFIXES:
            raise HTTPException(status_code=415, detail=f"Unsupported file type: {name or 'unnamed'}")
        content = await uploaded.read(_MAX_UPLOAD_FILE_BYTES + 1)
        if len(content) > _MAX_UPLOAD_FILE_BYTES:
            raise HTTPException(status_code=413, detail=f"{name} exceeds the 20 MiB per-file limit.")
        total_bytes += len(content)
        if total_bytes > _MAX_UPLOAD_TOTAL_BYTES:
            raise HTTPException(status_code=413, detail="Upload exceeds the 50 MiB total request limit.")
        uploads.append((name, content))

    try:
        count, issues = await asyncio.to_thread(_index_uploads, session_id, uploads, get_pipeline())
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=f"Could not index uploaded files: {exc}") from exc
    with _upload_lock:
        indexed_count = len(_upload_sessions[session_id]["records"])
    return {"session_id": session_id, "new_chunks": count, "total_uploaded_chunks": indexed_count, "issues": issues}


@app.delete("/uploads/{session_id}")
def clear_upload_session(session_id: str) -> dict[str, str]:
    with _upload_lock:
        _upload_sessions.pop(session_id, None)
    return {"status": "cleared"}


@app.post("/ask/stream")
async def ask_stream(request: RAGRequest) -> StreamingResponse:
    """Stream state transitions as NDJSON, followed by the complete RAG response."""
    pipeline = get_pipeline()
    retriever = _session_retriever(request.upload_session_id, pipeline.retriever, request.question)
    queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def run_workflow() -> None:
        try:
            response = pipeline.run(
                question=request.question,
                top_k=request.top_k,
                max_retries=request.max_retries,
                retriever=retriever,
                on_transition=lambda transition: loop.call_soon_threadsafe(
                    queue.put_nowait, {"type": "transition", "data": transition}
                ),
            )
            event: dict[str, object] = {"type": "result", "data": response.model_dump()}
        except (ValueError, HTTPException) as exc:
            event = {"type": "error", "detail": str(exc)}
        except Exception as exc:  # Keep the client stream finite on unexpected model/index failures.
            event = {"type": "error", "detail": f"Workflow failed: {exc}"}
        loop.call_soon_threadsafe(queue.put_nowait, event)

    task = asyncio.create_task(asyncio.to_thread(run_workflow))

    async def events():
        while True:
            event = await queue.get()
            yield json.dumps(event, ensure_ascii=False) + "\n"
            if event["type"] in {"result", "error"}:
                break
        await task

    return StreamingResponse(events(), media_type="application/x-ndjson")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Group 125 Self-Corrective Agentic RAG.")
    parser.add_argument("--question", required=True, help="Finance question to answer")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k passages per retrieval")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        choices=(1, 2, 3),
        help="Maximum query-rewrite retries (1-3, default 2)",
    )
    args = parser.parse_args()

    pipeline = get_pipeline()
    result = pipeline.run(
        question=args.question,
        top_k=args.top_k,
        max_retries=args.max_retries,
    )
    print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
