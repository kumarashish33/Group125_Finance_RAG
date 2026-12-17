
# Group 125 – Finance & Investment Research

## Group 125 Members:
Ashish Kumar — 2025aa05075  
Manish Agrawal — 2025aa05820  
Babar Aniket Prabhakar Vidya — 2025aa05166  
K Devi — 2025aa05152      

## Course
NLP Applications – Assignment 1 (GS-5)

## Project
Self-Corrective Agentic RAG

## Self-Corrective Agentic RAG for Finance & Investment Research

**Project:** NLP Applications — Assignment 1 (GS-5)  
**Prepared:** 17 December 2026  
**Implementation:** Python/FastAPI, HTML/CSS/JavaScript, MiniLM embeddings, FAISS

## 1. System overview

The application retrieves finance evidence from a persistent approved-corpus index and, optionally, from documents uploaded to the current in-memory session. It grades retrieved passages, rewrites and retries a query when evidence is insufficient, generates an answer from relevant passages, and checks generated claims against evidence. If it cannot establish sufficient support, it returns an insufficient-evidence response. The standard application path exposes live state transitions and retains a structured audit log.

**Request flow:** UI → frontend proxy → FastAPI `/ask/stream` → retrieval → relevance grading → (rewrite/retrieve retry if needed) → answer generation → groundedness verification → answer plus audit. The `/ask` JSON endpoint remains available for non-streaming callers.

The local backend can use its deterministic heuristic grader/rewriter/generator/verifier or a configured compatible LLM provider. A confidence label is heuristic and is not a calibrated probability.

## 2. Run locally (macOS/Linux)

1. Install Python 3.12 and create/activate an environment from the project root.
2. Install project dependencies with `python -m pip install -r requirements.txt`.
3. For image/scanned-PDF OCR or source-based re-indexing, install Tesseract with English language data and verify `tesseract --list-langs` includes `eng`. The prebuilt index can be queried without running OCR.
4. Open two terminals in the project root. Start the API in one with `uvicorn backend_api:app --host 127.0.0.1 --port 8000`; in the other start the UI with `python frontend_server.py --host 127.0.0.1 --port 3000`.
5. Open `http://127.0.0.1:3000`. Ask a sample question, inspect the confidence, citations, chunk grades, rewritten queries, verification, and state trace. Upload files through Session Documents to add session-only evidence.
6. Run validation with `python evaluate_rag.py` and `python -m pytest -v`.

The first model load may download `sentence-transformers/all-MiniLM-L6-v2` and requires network access unless that model is already cached. Configure an external provider only when desired; keep credentials in a local ignored `.env` file and never package secrets.

### Windows notes

Use Python 3.12 in a virtual environment and `python -m pip install -r requirements.txt`. Install Tesseract with English data for OCR. Start the same two services using the commands above in separate terminals; use the environment's Python executable consistently.
