"""FastAPI entrypoint for the shared inference host."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .manager import (
    BusyError,
    FeatureShapeError,
    ModelLoadError,
    ModelManager,
    UnknownModelError,
)

logger = logging.getLogger("inference.api")

# Make the "inference.*" loggers (load/evict events) visible when no logging
# is configured yet; a no-op if the host process already configured logging.
logging.basicConfig(level=logging.INFO)
logging.getLogger("inference").setLevel(logging.INFO)

DEFAULT_MEMORY_LIMIT_BYTES = 256 * 1024 * 1024  # 256 MiB


class InferRequest(BaseModel):
    model: str = Field(..., min_length=1, examples=["line_alpha"])
    features: list[float] = Field(..., min_length=1)


class InferResponse(BaseModel):
    model: str
    class_index: int
    label: str
    scores: list[float]


def create_app(manager: ModelManager | None = None) -> FastAPI:
    """Build the app. ``manager`` may be injected (tests); otherwise one is
    created from environment configuration at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.manager = manager or ModelManager(
            model_dir=os.environ.get("MODEL_DIR", "./weights"),
            memory_limit_bytes=int(
                os.environ.get(
                    "MEMORY_LIMIT_BYTES", str(DEFAULT_MEMORY_LIMIT_BYTES)
                )
            ),
        )
        yield

    app = FastAPI(
        title="Shared Sorting-Line Inference Host",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.post("/infer", response_model=InferResponse)
    async def infer(req: InferRequest, request: Request) -> InferResponse:
        mgr: ModelManager = request.app.state.manager
        features = np.asarray(req.features, dtype=np.float32)
        try:
            idx, label, scores = await mgr.infer(req.model, features)
        except UnknownModelError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except BusyError as exc:
            raise HTTPException(
                status_code=503, detail=str(exc), headers={"Retry-After": "1"}
            ) from exc
        except ModelLoadError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except FeatureShapeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return InferResponse(
            model=req.model, class_index=idx, label=label, scores=scores
        )

    @app.get("/models")
    async def models(request: Request) -> dict:
        return {"models": await request.app.state.manager.list_models()}

    @app.get("/stats")
    async def stats(request: Request) -> dict:
        return await request.app.state.manager.stats()

    return app


app = create_app()
