"""FastAPI app: POST /api/respond runs the model; everything else serves the static site in web/."""
from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from emo import infer
from emo.infer import MAX_CHARS
from emo.ratelimit import RateLimiter

WEB_DIR = Path(os.environ.get("EMO_WEB_DIR") or Path(__file__).resolve().parents[2] / "web")
BUSY_WAIT_S = 45.0

# The GitHub Pages site may call a locally running server; nothing else gets cross-origin access.
ALLOWED_ORIGINS = ["http://localhost:8000", "http://127.0.0.1:8000", "https://yenigalladheeraj.github.io"]


class RespondRequest(BaseModel):
    # Over-long messages are truncated by infer.respond (reported via "truncated"), not rejected.
    text: str = Field(default="", max_length=MAX_CHARS * 10)


def client_key(request: Request) -> str:
    """Rate-limit key. Behind a trusted proxy (the Hugging Face Space) the client is the first X-Forwarded-For entry."""
    if os.environ.get("EMO_TRUST_PROXY") == "1":
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def create_app(
    generate: infer.Generate | None = None,
    rate_limit: tuple[int, float] = (10, 60.0),
    preload: bool = False,
) -> FastAPI:
    """`rate_limit` is (calls, seconds) per client; one generation runs at a time (the Space has 2 CPUs)."""
    limiter = RateLimiter(*rate_limit)
    busy = threading.Semaphore(1)
    app = FastAPI(title="Attune", docs_url=None, redoc_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["POST", "GET"], allow_headers=["content-type"])

    if preload and generate is None:
        threading.Thread(target=infer.preload, daemon=True).start()

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "ready": generate is not None or infer.is_ready()}

    @app.post("/api/respond")
    def respond(req: RespondRequest, request: Request) -> dict:
        if not limiter.allow(client_key(request)):
            raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute.")
        if not busy.acquire(timeout=BUSY_WAIT_S):
            raise HTTPException(status_code=503, detail="The model is busy. Please try again shortly.")
        try:
            return infer.respond(req.text, generate)
        finally:
            busy.release()

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app(preload=os.environ.get("EMO_PRELOAD") == "1")
