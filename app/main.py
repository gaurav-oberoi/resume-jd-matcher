"""FastAPI service exposing the resume/JD matcher plus a tiny demo UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .matcher import match

app = FastAPI(
    title="resume-jd-matcher",
    description="Score a resume against a job description, fully offline.",
    version="1.0.0",
)

_STATIC_DIR = Path(__file__).parent / "static"


class MatchRequest(BaseModel):
    resume: str = Field(..., min_length=1)
    job_description: str = Field(..., min_length=1)


@app.post("/api/match")
def match_endpoint(req: MatchRequest) -> dict:
    try:
        return match(req.resume, req.job_description).as_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")
