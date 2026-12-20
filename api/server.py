"""FastAPI backend with SSE streaming and live telemetry.

Endpoints
---------
``POST /generate``
    Body (JSON):
        ``{
          "mode": "baseline" | "speculative" | "kv_eviction" | "hybrid",
          "prompt": "...",
          "max_new_tokens": 128,
          "temperature": 0.0,
          "top_p": 1.0,
          "draft_k": 5,
          "mock": false
        }``
    Response: ``text/event-stream`` yielding ``token`` events followed by a
    final ``telemetry`` event with the full metrics dict.

``GET /health``   -> ``{"status": "ok"}``
``GET /modes``    -> list of supported modes + current defaults

Engines are lazily instantiated per (mode, mock) pair and cached for the
lifetime of the process. Run with::

    uvicorn api.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.factory import MODES, build_engine, default_config  # noqa: E402

app = FastAPI(title="hybrid-llm-engine", version="0.1.0")

# --------------------------------------------------------------------------- #
# Configuration / engine registry
# --------------------------------------------------------------------------- #

SERVER_MOCK = os.environ.get("HLE_MOCK", "0") == "1"
DEVICE = os.environ.get("HLE_DEVICE", "auto")

_engine_cache: Dict[str, Any] = {}


def _get_engine(mode: str, mock: bool):
    key = f"{mode}:{int(mock)}"
    if key not in _engine_cache:
        _engine_cache[key] = build_engine(mode, mock=mock, device=DEVICE)
    return _engine_cache[key]


class GenerateRequest(BaseModel):
    mode: str = Field(default="hybrid", description="Decoding mode")
    prompt: str = Field(default="The capital of France is")
    max_new_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    draft_k: Optional[int] = Field(default=None, ge=1, le=16)
    mock: Optional[bool] = Field(
        default=None, description="Override server mock mode for this request"
    )


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "mock": str(SERVER_MOCK), "device": DEVICE}


@app.get("/modes")
def modes() -> Dict[str, Any]:
    cfg = default_config()
    return {
        "modes": list(MODES),
        "defaults": cfg,
        "server": {"mock": SERVER_MOCK, "device": DEVICE},
    }


@app.post("/generate")
def generate(req: GenerateRequest):
    mode = req.mode.lower()
    if mode not in MODES:
        raise HTTPException(400, f"Unknown mode {mode!r}; expected {MODES}")

    mock = SERVER_MOCK if req.mock is None else req.mock
    try:
        engine = _get_engine(mode, mock)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"Engine init failed: {exc}") from exc

    def sse_stream():
        t0 = time.perf_counter()
        gen_kwargs: Dict[str, Any] = {}
        if mode in ("speculative", "hybrid") and req.draft_k is not None:
            gen_kwargs["draft_k"] = req.draft_k
        try:
            result = engine.generate(
                req.prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                **gen_kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            payload = {"type": "error", "error": str(exc)}
            yield f"data: {json.dumps(payload)}\n\n"
            return

        tok = getattr(engine, "tokenizer", None)
        # Stream tokens one-by-one (replay) so clients see progressive output.
        for i, tid in enumerate(result.token_ids):
            piece = ""
            if tok is not None:
                try:
                    piece = tok.decode([tid], skip_special_tokens=True)
                except Exception:  # noqa: BLE001
                    piece = ""
            yield f"data: {json.dumps({'type': 'token', 'index': i, 'id': tid, 'text': piece})}\n\n"
            time.sleep(0.005)

        telemetry = result.metrics.as_dict()
        telemetry["mode"] = result.mode
        telemetry["wall_time_sec"] = round(time.perf_counter() - t0, 4)
        telemetry["generated_text"] = result.text
        yield f"data: {json.dumps({'type': 'telemetry', **telemetry})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        sse_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
