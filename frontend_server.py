"""Frontend web server for Member 4 UI with /api proxy to Member 3 backend."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable, Optional
import urllib.error
import urllib.request

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
import uvicorn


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

    @frontend_app.get("/api/health")
    def proxy_health() -> JSONResponse:
        status, payload = proxy_fn("GET", f"{base}/health", None)
        return JSONResponse(status_code=status, content=payload)

    @frontend_app.post("/api/ask")
    async def proxy_ask(request: Request) -> JSONResponse:
        body = await request.body()
        status, payload = proxy_fn("POST", f"{base}/ask", body)
        return JSONResponse(status_code=status, content=payload)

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
