"""FastAPI app: POST /api/respond runs the model; everything else serves the static site in web/."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from emo import infer
from emo.infer import MAX_CHARS

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

# The GitHub Pages site may call a locally running server; nothing else gets cross-origin access.
ALLOWED_ORIGINS = ["http://localhost:8000", "http://127.0.0.1:8000", "https://yenigalladheeraj.github.io"]


class RespondRequest(BaseModel):
    # Over-long messages are truncated by infer.respond (reported via "truncated"), not rejected.
    text: str = Field(default="", max_length=MAX_CHARS * 10)


def create_app(generate: infer.Generate | None = None) -> FastAPI:
    app = FastAPI(title="Attune", docs_url=None, redoc_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["POST", "GET"], allow_headers=["content-type"])

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/respond")
    def respond(req: RespondRequest) -> dict:
        return infer.respond(req.text, generate)

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
