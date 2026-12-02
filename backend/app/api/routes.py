"""HTTP API for Kaikau SOYA.

POST /api/chat              streaming answer (text/event-stream; one JSON event per `data:` line)
GET  /api/health            service + component status (LLM key present, models, index)
GET  /api/forecast          price forecast (?horizon_days=1|7|15|30)
GET  /api/market/snapshot   latest historical mandi snapshot
GET  /api/tools             tool catalogue
POST /api/tools/{name}      run one tool directly with a JSON body of arguments
"""
from __future__ import annotations

import asyncio
import json
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agents.agent import run_agent
from app.core.config import settings
from app.core.paths import FORECAST_MODELS, active_index_dir
from app.tools.registry import TOOLS, run_tool

router = APIRouter(prefix="/api")

MAX_MESSAGES = 40
MAX_CHARS = 12000


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=MAX_CHARS * 4)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1)


def _sse(ev: dict) -> str:
    return f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"


@router.post("/chat")
async def chat(req: ChatRequest):
    msgs = [m.model_dump() for m in req.messages][-MAX_MESSAGES:]
    if msgs[-1]["role"] != "user" or not msgs[-1]["content"].strip():
        raise HTTPException(422, "Last message must be a non-empty user message.")
    if len(msgs[-1]["content"]) > MAX_CHARS:
        raise HTTPException(413, f"Message too long (max {MAX_CHARS} characters).")
    while msgs and msgs[0]["role"] != "user":   # API requires a user turn first
        msgs.pop(0)

    async def gen():
        try:
            async for ev in run_agent(msgs):
                yield _sse(ev)
        except asyncio.CancelledError:  # client disconnected
            raise
        except Exception as e:
            yield _sse({"type": "error", "message": f"{type(e).__name__}: {str(e)[:300]}"})
            yield _sse({"type": "done", "mode": "error"})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/health")
def health():
    latest = FORECAST_MODELS / "latest.json"
    stats = active_index_dir() / "index_stats.json"
    return {
        "status": "ok",
        "app": "Kaikau SOYA",
        "llm": {"available": settings.llm_available, "model": settings.model if settings.llm_available else None,
                "mode": "llm" if settings.llm_available else "offline-evidence"},
        "forecast_model": json.loads(latest.read_text()) if latest.exists() else None,
        "rag_index": json.loads(stats.read_text()) if stats.exists() else None,
    }


@router.get("/forecast")
def forecast(horizon_days: int = Query(15, ge=1, le=30), market: str = "Indore"):
    out = run_tool("soybean_price_forecast", {"horizon_days": horizon_days, "market": market})
    if "error" in out:
        raise HTTPException(503, out["error"])
    return out


@router.get("/market/snapshot")
def snapshot(centre: str | None = None):
    out = run_tool("mandi_market_analysis", {"focus": "overview", "centre": centre})
    if "error" in out:
        raise HTTPException(503, out["error"])
    return out


@router.get("/tools")
def tools():
    return [{"name": t["name"], "description": t["description"]} for t in TOOLS]


@router.post("/tools/{name}")
async def tool(name: str, args: dict):
    if name not in {t["name"] for t in TOOLS}:
        raise HTTPException(404, f"Unknown tool '{name}'.")
    out = await asyncio.to_thread(run_tool, name, args)
    if "error" in out:
        raise HTTPException(400, out["error"])
    return out
