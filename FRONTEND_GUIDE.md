# Member 4 Frontend & Evaluation Guide

This guide covers the **Member 4 UI** (`frontend/` + `frontend_server.py`) and **end-to-end evaluation harness** (`evaluate_rag.py`) for Group 125's Self-Corrective Agentic RAG system.

## 1. Files Included
- `frontend/index.html` — Interactive research UI (query controls, sample prompts, session history, verified answer + confidence card, citations grid, and tabbed audit log inspector).
- `frontend/styles.css` — Responsive styling for desktop and mobile viewports.
- `frontend/app.js` — Client logic consuming `GET /api/health` and `POST /api/ask`, plus JSON audit export.
- `frontend_server.py` — Serves `frontend/` on port `3000` and proxies `/api/*` to Member 3's `backend_api.py` on port `8000` (so it works seamlessly in both GitHub Codespaces and local browsers without cross-origin issues).
- `evaluate_rag.py` — Runs a 6-question finance + out-of-corpus evaluation suite against `indexes/finance-approved.zip` and reports status accuracy, citation match rate, verification pass rate, mean retries, and p50/p95 latency.
- `tests/test_frontend_ui.py` — Automated tests for the frontend assets, `/api` proxy routes, and evaluation harness.

## 2. Running the Full Stack (Backend + Frontend)

Open **two terminals** in `Group125_Finance_RAG/`:

**Terminal 1 — Start Member 3 Backend (port 8000):**
```sh
uvicorn backend_api:app --host 0.0.0.0 --port 8000
```

**Terminal 2 — Start Member 4 Frontend (port 3000):**
```sh
python frontend_server.py --port 3000
```

Then open **`http://localhost:3000`** (or click **Open in Browser** on port `3000` in GitHub Codespaces).

## 3. Running Evaluation & Tests

**Run the Member 4 evaluation benchmark:**
```sh
python evaluate_rag.py
```

**Run all tests (Member 3 + Member 4):**
```sh
python -m pytest -v
```
