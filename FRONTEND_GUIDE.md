# Member 4 Frontend & Evaluation Guide

This guide covers the **Member 4 UI** (`frontend/` + `frontend_server.py`) and **end-to-end evaluation harness** (`evaluate_rag.py`) for Group 125's Self-Corrective Agentic RAG system.

## 1. Files Included
- `frontend/index.html` — Interactive research UI (query controls, bulk session upload, sample prompts, session history, side-by-side verified answer and audit, citations, and workflow progress).
- `frontend/styles.css` — Responsive styling for desktop and mobile viewports.
- `frontend/app.js` — Client logic consuming `GET /api/health`, multipart uploads, and streamed `POST /api/ask/stream`, plus session audit export.
- `frontend_server.py` — Serves `frontend/` on port `3000` and proxies `/api/*` to Member 3's `backend_api.py` on port `8000` (so it works seamlessly in both GitHub Codespaces and local browsers without cross-origin issues).
- `evaluate_rag.py` — Runs a 6-question finance + out-of-corpus evaluation suite against `indexes/finance-approved.zip` and reports status accuracy, citation match rate, verification pass rate, mean retries, and p50/p95 latency.
- `tests/test_frontend_ui.py` — Automated tests for the frontend assets, `/api` proxy routes, and evaluation harness.

## 2. Running the Full Stack (Backend + Frontend)

Install dependencies with `python -m pip install -r requirements.txt`, then open **two terminals** in `Group125_Finance_RAG/`:

**Terminal 1 — Start Member 3 Backend (port 8000):**
```sh
uvicorn backend_api:app --host 0.0.0.0 --port 8000
```

**Terminal 2 — Start Member 4 Frontend (port 3000):**
```sh
python frontend_server.py --port 3000
```

Then open **`http://localhost:3000`** (or click **Open in Browser** on port `3000` in GitHub Codespaces).

## 3. Upload behavior and limits

The UI accepts multiple `.pdf`, `.txt`, `.png`, `.jpg`, and `.jpeg` files at once. The backend enforces a maximum of 10 files per request, 20 MiB per file, 50 MiB total per request, and 100 MiB cumulative per session. PDFs use embedded text where available and OCR for scanned pages; images use Tesseract OCR. Uploads are held as an in-memory FAISS index, isolated by an unguessable session ID, and combined at query time with the approved index. They do not modify the approved corpus or persist across backend restarts. Clear the session from the UI when finished. Do not upload confidential material to a shared deployment.

The answer and audit panels are side by side on wide screens and stack on mobile. Workflow states stream during a query. After a response, use Export CSV, Export PDF, or Export JSON to download the current session. CSV contains one row per audit event. PDF includes the answers, queries, grades, citations, state transitions, and claim checks. JSON also includes aggregate session counts.

On Windows the backend can find Tesseract in standard installation locations. If you installed it in a custom location, set `TESSERACT_CMD` to the executable path before starting the backend.

To ask about a specific upload, include its filename in the question. For example, upload `Image 2.png` and ask which CPI series appear in its legend. The audit log identifies the uploaded image as the evidence source.

## 4. Running Evaluation & Tests

**Run the Member 4 evaluation benchmark:**
```sh
python evaluate_rag.py
```

**Run all tests (Member 3 + Member 4):**
```sh
python -m pytest -v
```

Task B enhancements are proposals only; see [RETRIEVAL_DESIGN.md](RETRIEVAL_DESIGN.md#task-b-enhancement-proposals-not-implemented).
