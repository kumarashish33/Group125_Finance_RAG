"""Frontend web server for Member 4 UI with /api proxy to Member 3 backend."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable, Literal, Optional
import urllib.error
import urllib.request

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
import uvicorn

from audit_export import audit_csv, audit_pdf
from rag_schemas import RAGResponse


FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
DEFAULT_BACKEND_URL = os.environ.get("RAG_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


def _default_forwarder(method: str, url: str, body: Optional[bytes]) -> tuple[int, dict[str, Any]]:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return exc.code, {"detail": detail}
    except urllib.error.URLError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach Member 3 backend at {url}: {exc.reason}",
        ) from exc


def _open_raw_forwarder(method: str, url: str, body: bytes, content_type: str):
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": content_type}, method=method,
    )
    return urllib.request.urlopen(req, timeout=300.0)


def create_frontend_app(
    backend_url: str = DEFAULT_BACKEND_URL,
    forwarder: Optional[Callable[[str, str, Optional[bytes]], tuple[int, dict[str, Any]]]] = None,
) -> FastAPI:
    """Create the FastAPI app serving Member 4 static assets and /api proxy."""
    base = backend_url.rstrip("/")
    proxy_fn = forwarder or _default_forwarder

    frontend_app = FastAPI(
        title="Group 125 Finance RAG — Member 4 Frontend",
        version="1.0.0",
    )

    @frontend_app.get("/")
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html", media_type="text/html")

    @frontend_app.get("/styles.css")
    def styles() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")

    @frontend_app.get("/app.js")
    def script() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "app.js", media_type="application/javascript")

    @frontend_app.post("/api/audit/{file_format}")
    def export_audit(file_format: Literal["csv", "pdf"], responses: list[RAGResponse]) -> Response:
        if not responses:
            raise HTTPException(status_code=422, detail="Run a query before exporting an audit report.")
        render, media_type = {
            "csv": (audit_csv, "text/csv"),
            "pdf": (audit_pdf, "application/pdf"),
        }[file_format]
        return Response(
            render(responses),
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="rag_audit_session_report.{file_format}"'},
        )

    @frontend_app.get("/api/health")
    def proxy_health() -> JSONResponse:
        status, payload = proxy_fn("GET", f"{base}/health", None)
        return JSONResponse(status_code=status, content=payload)

    @frontend_app.post("/api/ask")
    async def proxy_ask(request: Request) -> JSONResponse:
        body = await request.body()
        status, payload = proxy_fn("POST", f"{base}/ask", body)
        return JSONResponse(status_code=status, content=payload)

    @frontend_app.post("/api/uploads")
    async def proxy_uploads(request: Request) -> JSONResponse:
        body = await request.body()
        upload_url = f"{base}/uploads"
        if request.url.query:
            upload_url = f"{upload_url}?{request.url.query}"
        try:
            with _open_raw_forwarder(
                "POST", upload_url, body, request.headers.get("content-type", "")
            ) as response:
                return JSONResponse(status_code=response.status, content=json.loads(response.read()))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            return JSONResponse(status_code=exc.code, content={"detail": detail})
        except urllib.error.URLError as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach Member 3 backend: {exc.reason}") from exc

    @frontend_app.delete("/api/uploads/{session_id}")
    def proxy_clear_uploads(session_id: str) -> JSONResponse:
        status, payload = proxy_fn("DELETE", f"{base}/uploads/{session_id}", None)
        return JSONResponse(status_code=status, content=payload)

    @frontend_app.post("/api/ask/stream")
    async def proxy_stream_ask(request: Request):
        body = await request.body()
        try:
            upstream = _open_raw_forwarder(
                "POST", f"{base}/ask/stream", body, "application/json"
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            return JSONResponse(status_code=exc.code, content={"detail": detail})
        except urllib.error.URLError as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach Member 3 backend: {exc.reason}") from exc

        def stream_bytes():
            try:
                while line := upstream.readline():
                    yield line
            finally:
                upstream.close()

        return StreamingResponse(stream_bytes(), media_type="application/x-ndjson")

    return frontend_app


app = create_frontend_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Group 125 Member 4 Frontend Server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--backend-url", default=DEFAULT_BACKEND_URL)
    args = parser.parse_args()

    uvicorn.run(create_frontend_app(backend_url=args.backend_url), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
