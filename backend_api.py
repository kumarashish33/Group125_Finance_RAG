"""Runnable FastAPI & CLI backend entry point for Member 3 Self-Corrective Agentic RAG."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import json
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from rag_config import RAGConfig
from rag_schemas import RAGRequest, RAGResponse
from rag_workflow import SelfCorrectiveRAG


_pipeline: Optional[SelfCorrectiveRAG] = None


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
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
