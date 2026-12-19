"""Endpoint Tabel 3.3: klasifikasi, riwayat, metrik, dan kesehatan layanan."""

import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

from .db import History
from .model import load_frozen_model
from .settings import Settings

log = logging.getLogger("banking77")


class ClassifyRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def trimmed_length(cls, value):
        value = value.strip()
        if not 1 <= len(value) <= Settings.max_chars:
            raise ValueError(f"text harus 1–{Settings.max_chars} karakter setelah spasi di tepi dihapus")
        return value


class ClassifyResponse(BaseModel):
    prediction_id: int
    intent: str
    model_version: str
    pipeline_latency_ms: float


def create_app(settings=None, loader=load_frozen_model):
    settings = settings or Settings()
    state = {"model": None, "error": None}

    @asynccontextmanager
    async def lifespan(app):
        try:
            state["model"] = loader(settings)
            log.info("Model %s siap", state["model"].version)
        except Exception as exc:  # layanan tetap hidup dan melaporkan belum siap
            state["error"] = f"{type(exc).__name__}: {exc}"
            log.error("Model gagal dimuat: %s", state["error"])
        yield

    app = FastAPI(title="Banking77 Intent API", version="1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])
    history = History(settings.database)

    def ready_model():
        if state["model"] is None:
            raise HTTPException(status_code=503, detail="Model belum siap. Periksa /health.")
        return state["model"]

    @app.get("/health")
    def health():
        model = state["model"]
        body = {"status": "ready" if model else "not_ready",
                "model_version": model.version if model else None, "error": state["error"]}
        if model is None:
            raise HTTPException(status_code=503, detail=body)
        return body

    @app.post("/api/v1/classify", response_model=ClassifyResponse)
    def classify(request: ClassifyRequest):
        model = ready_model()
        begin = time.perf_counter_ns()
        intent = model.predict(request.text)
        latency_ms = (time.perf_counter_ns() - begin) / 1e6
        prediction_id, _ = history.add(request.text, intent, model.version, latency_ms)
        return ClassifyResponse(prediction_id=prediction_id, intent=intent, model_version=model.version,
                                pipeline_latency_ms=latency_ms)

    @app.get("/api/v1/predictions")
    def predictions(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
        total, items = history.page(limit, offset)
        return {"total": total, "limit": limit, "offset": offset, "items": items}

    @app.get("/api/v1/model/metrics")
    def metrics():
        selection = json.loads(settings.selection.read_text(encoding="utf-8"))
        body = {"model_selection": selection,
                "serving_model_version": state["model"].version if state["model"] else None}
        for name, path in settings.metrics.items():
            body[name] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        return body

    return app

