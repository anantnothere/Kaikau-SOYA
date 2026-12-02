"""Kaikau SOYA FastAPI application.

Run (from backend/):  uvicorn app.main:app --port 8000
"""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Kaikau SOYA API", version="1.0.0",
              description="Soybean science, market intelligence and food innovation — by Kaikau.")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
                   allow_origin_regex=settings.cors_origin_regex,
                   allow_methods=["GET", "POST"], allow_headers=["*"])
app.include_router(router)


@app.get("/")
def root():
    return {"app": "Kaikau SOYA", "docs": "/docs", "health": "/api/health"}
