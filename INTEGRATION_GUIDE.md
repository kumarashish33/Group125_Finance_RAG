# Member 3 Integration & Workflow Guide

This guide documents the Self-Corrective Agentic RAG backend (`backend_api.py` and `rag_workflow.py`) for **Group 125 — Finance & Investment Research**, designed for Member 4's UI integration.

## 1. Architecture & State Machine

`SelfCorrectiveRAG` loads `indexes/finance-approved.zip` **once** via `Retriever` (from `ingestion_retrieval.py`) and reuses that single instance across the original question and all rewritten queries.

```
INIT -> RETRIEVE -> GRADE
  |-- (sufficient evidence) -> SUFFICIENT_EVIDENCE -> GENERATE -> VERIFY -> COMPLETED
  |-- (insufficient & retries < max_retries) -> REWRITE -> RETRIEVE -> GRADE ...
  '-- (insufficient & retries == max_retries) -> EXHAUSTED_RETRIES -> FALLBACK -> COMPLETED
```

- **Original Question Preservation:** Every `GRADE`, `GENERATE`, and `VERIFY` step evaluates against `original_question`, even when `REWRITE` issues modified search queries.
- **Bounded Retries & Early Stopping:** `max_retries` is configurable from `1` to `3` (default `2`). The loop stops immediately once `min_relevant_passages` (default `1`) is met.
- **Session Upload Retrieval:** The optional `upload_session_id` on a question request merges that session's uploaded-document FAISS hits with the approved corpus results. Uploaded documents are explicitly marked `uploaded_unverified`, remain isolated from the approved index, and are discarded when the backend restarts or the session is cleared.
- **Live State Events:** `POST /ask/stream` streams newline-delimited JSON (`transition` events followed by a `result` or `error` event). The regular `POST /ask` endpoint remains available for non-streaming callers.

## 2. Relevance Criteria, Thresholds & Confidence Rubric

Cosine similarity (`score`) is treated strictly as a **ranking signal**, not standalone proof of relevance. A chunk is graded `Relevant` only if it passes both ranking and evidence checks:

| Parameter | Default | Role |
|---|---|---|
| `top_k` | `5` | Passages retrieved per query round |
| `max_retries` | `2` | Maximum query-rewrite retries (allowed: `1–3`) |
| `min_cosine_score` | `0.25` | Ranking floor; chunks below this require >= 50% term coverage |
| `strong_cosine_score` | `0.55` | High-ranking cosine band used in confidence scoring |
| `min_relevant_passages` | `1` | Minimum `Relevant` passages to stop retrying early |

**Relevance Criteria (`Relevant` vs `Irrelevant`):**
1. **Substantive Content:** Rejects empty chunks, Table-of-Contents dot leaders, and non-substantive fragments.
2. **Evidence & Term Coverage:** Checks whether the passage contains answer-bearing evidence (content term overlap >= 35% and >= 2 key terms for multi-word queries, expanding finance acronyms like `RBI`, `CPI`, `NBFC`, `SEBI`, `NSE`, `FY26`).
3. **Entity, Period & Numeric Alignment:** Rejects passages that only match a generic year/quarter (e.g., `Q4` or `2026`) without matching the core subject, or lack numeric data for quantitative questions.

**Confidence Rubric:**
- **High:** `status == "answered"`, all claims pass verification, `top_score >= 0.55`, and either `retries_used == 0` or `>= 2` relevant passages found.
- **Medium:** `status == "answered"`, all claims pass verification, and either `retries_used >= 1` or `0.25 <= top_score < 0.55`.
- **Low:** `status == "insufficient_evidence"`, verification failed, or `top_score < 0.25`.

## 3. Model & Environment Configuration

Copy `.env.example` to `.env` (already in `.gitignore`; **never commit API keys**):

```sh
cp .env.example .env
```

Supported `RAG_LLM_PROVIDER` modes:
- `local` (default when no key is set): Deterministic local-heuristic grader, finance acronym rewriter, extractive grounded generator, and deterministic figure/unit/period/entity claim verifier.
- `openai`: Set `OPENAI_API_KEY` and optional `RAG_MODEL` (default `gpt-4o-mini`).
- `gemini`: Set `GEMINI_API_KEY` and optional `RAG_MODEL` (default `gemini-2.5-flash`).
- `openai_compatible`: Set `RAG_API_BASE` (e.g., `http://localhost:11434/v1` for local Ollama) and `RAG_MODEL`.

## 4. Running the Backend

**Install dependencies:**
```sh
python -m pip install -r requirements.txt
```

**Start the FastAPI server (for Member 4 UI):**
```sh
uvicorn backend_api:app --host 0.0.0.0 --port 8000
```
Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

**Run via CLI:**
```sh
python backend_api.py --question "How did the drivers of imported inflation shift from the COVID-19 pandemic to the West Asia conflict?"
```

## 5. Sample API Requests & Responses

### `POST /uploads`

Send multipart form data with one or more `files` fields. Optionally pass `session_id` as a query parameter to append to an existing upload session. Supported extensions are PDF, TXT, PNG, JPG, and JPEG; limits are 10 files per request, 20 MiB per file, 50 MiB total per request, and 100 MiB cumulative per session. The response includes the session ID, new and total indexed chunks, and extraction issues. `DELETE /uploads/{session_id}` clears the temporary session index.

### `POST /ask/stream`

Send the same JSON payload as `POST /ask`, optionally including `upload_session_id`. Each NDJSON line is either `{"type":"transition","data":...}` or the final `{"type":"result","data":...}`. If provided, the session retriever adds its evidence to the approved corpus search without changing the persistent index.

### `GET /health`
```json
{
  "status": "ok",
  "index_path": "indexes/finance-approved.zip",
  "chunks_loaded": 4164,
  "llm_provider": "local",
  "llm_model": "local-heuristic-v1",
  "default_top_k": 5,
  "default_max_retries": 2
}
```

### `POST /ask` — Request
```json
{
  "question": "How did the drivers of imported inflation shift from the COVID-19 pandemic to the West Asia conflict?",
  "top_k": 5,
  "max_retries": 2
}
```

### `POST /ask` — Answered Response (abbreviated)
```json
{
  "question": "How did the drivers of imported inflation shift from the COVID-19 pandemic to the West Asia conflict?",
  "status": "answered",
  "answer": "Shifting Drivers of Imported Inflation: ... [Shifting Drivers of Imported Inflation.pdf, p. 5].",
  "confidence": "High",
  "confidence_rationale": "High confidence: 5 relevant passage(s) retrieved (top cosine score 0.805, retries used: 0/2), and all 3 factual claim(s) passed verification.",
  "citations": [
    {
      "document_id": "PDF-011",
      "filename": "Shifting Drivers of Imported Inflation.pdf",
      "document_title": "Shifting Drivers of Imported Inflation: COVID-19 Pandemic to the West Asia Conflict",
      "page_number": 5,
      "chunk_id": "PDF-011:5:1",
      "source_url": "https://www.rbi.org.in/Scripts/BS_ViewBulletin.aspx?Id=24588",
      "score": 0.8053,
      "excerpt": "..."
    }
  ],
  "audit_log": {
    "original_query": "How did the drivers of imported inflation shift from the COVID-19 pandemic to the West Asia conflict?",
    "queries": [{"round": 0, "query": "...", "is_rewrite": false, "rewrite_reason": null}],
    "chunk_grades": [{"round": 0, "chunk_id": "PDF-011:5:1", "grade": "Relevant", "score": 0.8053, "reason": "..."}],
    "retries_used": 0,
    "max_retries": 2,
    "state_transitions": [
      {"from_state": "INIT", "to_state": "RETRIEVE", "round": 0, "timestamp_ms": 0.09, "detail": "..."}
    ],
    "verification": {
      "passed": true,
      "claims": [{"claim": "...", "status": "supported", "checked_figures": ["20", "30"], "checked_units": [], "checked_periods": [], "checked_entities": ["COVID-19", "NSO"]}],
      "unsupported_claims": [],
      "summary": "Verified 3/3 claims."
    },
    "latency_ms": 22.47,
    "model_info": {"retriever": "sentence-transformers/all-MiniLM-L6-v2", "llm_provider": "local", "llm_model": "local-heuristic-v1"}
  }
}
```

### `POST /ask` — Insufficient Evidence Fallback (abbreviated)
```json
{
  "question": "What was SpaceX Starship orbital payload mass in kilograms during Q4 2026?",
  "status": "insufficient_evidence",
  "answer": "Insufficient verified evidence in the approved finance corpus to answer this question reliably. No unverified figures, reporting periods, or claims were generated.",
  "confidence": "Low",
  "confidence_rationale": "Low confidence: Skipped generation because no sufficient relevant passages were found. (retries used: 2, relevant passages: 0).",
  "citations": [],
  "audit_log": {
    "retries_used": 2,
    "max_retries": 2,
    "verification": {"passed": false, "claims": [], "unsupported_claims": [], "summary": "..."}
  }
}
```
