"""API endpoints, streaming protocol, validation and error handling (offline mode)."""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def events(resp):
    return [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    assert j["app"] == "Kaikau SOYA" and j["llm"]["available"] is False and j["forecast_model"]


def test_forecast_endpoint_and_bounds():
    assert client.get("/api/forecast?horizon_days=7").status_code == 200
    assert client.get("/api/forecast?horizon_days=90").status_code == 422


def test_tools_listing_and_direct_call():
    assert len(client.get("/api/tools").json()) == 10
    r = client.post("/api/tools/soybean_nutrition_analyzer", json={"product_form": "tofu"})
    assert r.status_code == 200
    assert client.post("/api/tools/nope", json={}).status_code == 404


def test_chat_stream_offline_forecast():
    r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Forecast soybean prices for the next 15 days"}]})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = events(r)
    types = [e["type"] for e in ev]
    assert "forecast" in types and types[-1] == "done"
    text = "".join(e["delta"] for e in ev if e["type"] == "text")
    assert "₹" in text and "not a live price" in text.lower()


@pytest.mark.parametrize("body,code", [
    ({"messages": []}, 422),
    ({"messages": [{"role": "assistant", "content": "hi"}]}, 422),
    ({"messages": [{"role": "user", "content": "   "}]}, 422),
    ({"messages": [{"role": "system", "content": "x"}]}, 422),
    ({"messages": [{"role": "user", "content": "x" * 13000}]}, 413),
])
def test_chat_validation(body, code):
    assert client.post("/api/chat", json=body).status_code == code


def test_chat_multi_turn_history_trimmed():
    msgs = [{"role": "assistant", "content": "Hello"}, {"role": "user", "content": "What is glycinin?"}]
    r = client.post("/api/chat", json={"messages": msgs})
    assert r.status_code == 200 and events(r)[-1]["type"] == "done"
