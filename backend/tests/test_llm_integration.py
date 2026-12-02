"""LLM tool-use loop with a mocked Anthropic client (no network, no key)."""
import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

import app.agents.agent as agent


@dataclass
class FakeSettings:
    llm_available: bool = True
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    max_tokens: int = 1000
    refusal_fallbacks: bool = True
    max_tool_rounds: int = 3


class FakeStream:
    def __init__(self, final, deltas):
        self.final, self.deltas = final, deltas

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        async def gen():
            for d in self.deltas:
                yield SimpleNamespace(type="text", text=d)
        return gen()

    async def get_final_message(self):
        return self.final


@dataclass
class FakeClient:
    script: list
    calls: list = field(default_factory=list)

    def _stream(self, **kw):
        self.calls.append(kw)
        final, deltas = self.script[len(self.calls) - 1]
        return FakeStream(final, deltas)

    @property
    def messages(self):
        return SimpleNamespace(stream=self._stream)

    @property
    def beta(self):
        return SimpleNamespace(messages=SimpleNamespace(stream=self._stream))


def _run(msgs):
    async def go():
        return [e async for e in agent.run_agent(msgs)]
    return asyncio.run(go())


def test_tool_loop(monkeypatch):
    tool_use = SimpleNamespace(type="tool_use", id="tu1", name="soybean_price_forecast", input={"horizon_days": 7})
    r1 = SimpleNamespace(stop_reason="tool_use", content=[tool_use])
    r2 = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="Done.")])
    fake = FakeClient(script=[(r1, ["Let me check. "]), (r2, ["Done."])])
    import anthropic
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda: fake)
    monkeypatch.setattr(agent, "settings", FakeSettings())
    ev = _run([{"role": "user", "content": "Forecast next week"}])
    types = [e["type"] for e in ev]
    assert types.count("tool") == 1 and "forecast" in types and ev[-1] == {"type": "done", "mode": "llm", "model": "claude-opus-5-5"}
    # second request carries assistant content unchanged + a tool_result for tu1
    convo = fake.calls[1]["messages"]   # same list object the agent keeps appending to
    assert convo[1] == {"role": "assistant", "content": [tool_use]}   # content passed back unchanged
    assert convo[2]["role"] == "user" and convo[2]["content"][0]["tool_use_id"] == "tu1"
    assert fake.calls[0]["output_config"] == {"effort": "medium"}
    assert "thinking" not in fake.calls[0]  # adaptive thinking is the model default; never send budget_tokens


def test_refusal_and_fallback_to_offline(monkeypatch):
    r = SimpleNamespace(stop_reason="refusal", content=[])
    fake = FakeClient(script=[(r, [])])
    import anthropic
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda: fake)
    monkeypatch.setattr(agent, "settings", FakeSettings())
    ev = _run([{"role": "user", "content": "x"}])
    assert any("can't help" in e.get("delta", "") for e in ev)

    def boom():
        raise RuntimeError("network down")
    monkeypatch.setattr(anthropic, "AsyncAnthropic", boom)
    ev = _run([{"role": "user", "content": "What is glycinin?"}])
    assert ev[-1]["mode"] == "offline" and any(e["type"] == "error_note" for e in ev)
