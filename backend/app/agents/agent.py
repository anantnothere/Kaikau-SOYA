"""Kaikau SOYA agent: Claude tool-use loop with token streaming, plus an offline
(no-API-key) mode that runs the deterministic tool plan and composes a grounded answer.

Event protocol (yielded dicts → Server-Sent Events):
  {"type":"status","text":...}            progress message
  {"type":"tool","name":...,"input":...}  a tool is being called
  {"type":"forecast","data":{...}}        forecast payload for the chart
  {"type":"citations","items":[...]}      de-duplicated sources from retrieval
  {"type":"text","delta":...}             streamed answer text
  {"type":"done","mode":"llm"|"offline"}  end
  {"type":"error","message":...}
"""
from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

from app.agents import router
from app.agents.prompts import system_blocks
from app.core.config import settings
from app.tools.registry import api_tools, run_tool

MAX_RESULT_CHARS = 24000


def _collect_citations(result: dict, acc: dict) -> None:
    def walk(o):
        if isinstance(o, dict):
            c = o.get("citation")
            if isinstance(c, dict) and c.get("label"):
                acc.setdefault(c["label"], c)
            if "label" in o and ("doi" in o or "url" in o) and o.get("label"):
                acc.setdefault(o["label"], {k: o.get(k) for k in ("label", "url", "year", "doi", "verified")} | {"type": "peer-reviewed / scholarly"})
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(result)


def _trim(result: dict) -> str:
    s = json.dumps(result, ensure_ascii=False, default=str)
    if len(s) <= MAX_RESULT_CHARS:
        return s
    if "path" in result:  # forecast: drop daily path detail for the model; UI still gets full data
        r = dict(result); r["path"] = [p for p in result["path"] if p.get("anchor")]; r["history"] = result.get("history", [])[-20:]
        s = json.dumps(r, ensure_ascii=False, default=str)
    return s[:MAX_RESULT_CHARS]


async def run_agent(messages: list[dict]) -> AsyncIterator[dict]:
    """messages: [{role, content}] plain-text history from the UI (last one is the user's)."""
    question = messages[-1]["content"]
    if settings.llm_available:
        try:
            async for ev in _run_llm(messages, question):
                yield ev
            return
        except Exception as e:  # graceful degradation
            import anthropic
            msg = str(e)
            if isinstance(e, anthropic.AuthenticationError):
                msg = "LLM authentication failed (check ANTHROPIC_API_KEY)."
            yield {"type": "status", "text": f"LLM unavailable ({type(e).__name__}); answering in offline evidence mode."}
            yield {"type": "error_note", "message": msg[:300]}
    async for ev in _run_offline(question):
        yield ev


async def _run_llm(messages: list[dict], question: str) -> AsyncIterator[dict]:
    import anthropic
    client = anthropic.AsyncAnthropic()
    convo: list = [{"role": m["role"], "content": m["content"]} for m in messages if m.get("content")]
    tools = api_tools()
    system = system_blocks(router.innovation_mode(question))
    cites: dict = {}
    for round_ in range(settings.max_tool_rounds + 1):
        kwargs = dict(model=settings.model, max_tokens=settings.max_tokens, system=system, tools=tools,
                      messages=convo, output_config={"effort": settings.effort})
        if round_ == settings.max_tool_rounds:
            kwargs.pop("tools")
            convo.append({"role": "user", "content": "Tool budget reached — answer now with the evidence gathered."})
        if settings.refusal_fallbacks and settings.model in ("claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5"):
            stream_cm = client.beta.messages.stream(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            stream_cm = client.messages.stream(**kwargs)
        async with stream_cm as stream:
            async for event in stream:
                if event.type == "text":
                    yield {"type": "text", "delta": event.text}
            final = await stream.get_final_message()
        if final.stop_reason == "refusal":
            yield {"type": "text", "delta": "\n\n_I can't help with that request._"}
            break
        convo.append({"role": "assistant", "content": final.content})  # keep thinking/tool blocks unchanged
        tool_uses = [b for b in final.content if b.type == "tool_use"]
        if final.stop_reason == "pause_turn":
            continue
        if final.stop_reason != "tool_use" or not tool_uses:
            break
        results = []
        for tu in tool_uses:
            yield {"type": "tool", "name": tu.name, "input": tu.input}
        outs = await asyncio.gather(*[asyncio.to_thread(run_tool, tu.name, tu.input) for tu in tool_uses])
        for tu, out in zip(tool_uses, outs):
            if tu.name == "soybean_price_forecast" and "path" in out:
                yield {"type": "forecast", "data": out}
            _collect_citations(out, cites)
            results.append({"type": "tool_result", "tool_use_id": tu.id, "content": _trim(out),
                            **({"is_error": True} if "error" in out else {})})
        convo.append({"role": "user", "content": results})
        yield {"type": "text", "delta": "\n\n"}
    if cites:
        yield {"type": "citations", "items": list(cites.values())[:20]}
    yield {"type": "done", "mode": "llm", "model": settings.model}


# ---------------------------------------------------------------- offline mode
def _fmt_passages(res: dict, n: int = 4) -> tuple[str, list]:
    lines, cits = [], []
    for p in (res.get("passages") or [])[:n]:
        body = p["text"].split("\n", 1)[-1].strip().replace("\n", " ")
        cits.append(p["citation"])
        lines.append(f"- {body[:520]}{'…' if len(body) > 520 else ''} [{len(cits)}]")
    return "\n".join(lines), cits


async def _run_offline(question: str) -> AsyncIterator[dict]:
    calls = router.plan(question)
    yield {"type": "status", "text": "Offline evidence mode (no LLM key configured): showing retrieved evidence and model outputs directly."}
    parts, cits_all = [], []
    for name, args in calls:
        yield {"type": "tool", "name": name, "input": args}
        out = await asyncio.to_thread(run_tool, name, args)
        if "error" in out:
            parts.append(f"> ⚠️ {name}: {out['error']}")
            continue
        if name == "soybean_price_forecast":
            yield {"type": "forecast", "data": out}
            a = out["anchors"]; lo = out["last_observation"]
            rows = "\n".join(f"| {k} | ₹{v['point']:,} | ₹{v['lo80']:,} – ₹{v['hi80']:,} | ₹{v['lo95']:,} – ₹{v['hi95']:,} | {v['model']} | {v['skill_vs_naive_pct']}% |" for k, v in a.items())
            drv = ", ".join(f"{d['feature']} ({d['contribution_pct']:+}%)" for d in out.get("drivers", []) if "feature" in d)
            parts.append(f"### Price forecast — {out['market']}\n**Last observation:** ₹{lo['price']:,}/qtl on {lo['date']} ({lo['source']}).\n\n"
                         f"| Horizon | Point | 80% interval | 95% interval | Model | MAE skill vs naive |\n|---|---|---|---|---|---|\n{rows}\n\n"
                         f"**Main model drivers (SHAP, {out['horizon_days']}-day):** {drv}\n\n" + "\n".join(f"- _{d}_" for d in out["disclosures"])
                         + (f"\n\n> {out['market_note']}" if out.get("market_note") else ""))
        elif name == "mandi_market_analysis":
            snap = out["latest_snapshot"]
            t = "\n".join(f"| {r['centre']} | {r['market_type']} | {r['state']} | ₹{r['price_inr_qtl']:,.0f} |" for r in snap)
            sp = out.get("mean_spread_vs_indore_plant") or {}
            spt = "\n".join(f"| {k} | {v['mean']:+,.0f} | {int(v['count'])} |" for k, v in list(sp.items())[:14])
            parts.append(f"### Market snapshot ({out['latest_snapshot_date']}, historical)\n| Centre | Type | State | Price |\n|---|---|---|---|\n{t}\n"
                         + (f"\n**Average spread vs Indore plant (₹/qtl, snapshot dates):**\n\n| Centre | Mean spread | n |\n|---|---|---|\n{spt}\n\n> {out.get('best_mandi_caveat','')}" if spt else "")
                         + (f"\n\n**Recent Indore monthly means:** " + ", ".join(f"{k}: ₹{v:,}" for k, v in out.get("indore_recent_monthly_mean", {}).items()) if out.get("indore_recent_monthly_mean") else ""))
        elif name == "soybean_nutrition_analyzer":
            c = out["composition_per_100g_as_is"]
            parts.append(f"### Composition — {c['product_form']} (per 100 g, as-is; {c['source']})\n| Moisture | Protein | Fat | Carbohydrate | Fibre | Energy | Protein (dry basis) |\n|---|---|---|---|---|---|---|\n"
                         f"| {c['moisture']} g | {c['protein']} g | {c['fat']} g | {c['carbohydrate']} g | {c['fibre']} g | {c['kcal']} kcal | {c['protein_dry_basis']}% |")
            txt, cc = _fmt_passages(out["evidence"]); cits_all += cc
            parts.append(_renumber(txt, cits_all, cc))
        elif name == "soybean_ingredient_explorer":
            ings = out["ingredients"][:4]
            parts.append("### Ingredients\n" + "\n".join(f"- **{i['name']}** — protein {i.get('protein_pct','n/a')}%; {i.get('production','')}. Uses: {', '.join(i.get('applications', []))}. Limitations: {', '.join(i.get('limitations', []))}." for i in ings))
        elif name == "soybean_research_citations":
            parts.append("### Relevant papers\n" + "\n".join(f"{p['ref']}. {p['label']} {('https://doi.org/' + p['doi']) if p.get('doi') else (p.get('url') or '')}" for p in out["papers"]))
        else:
            for key in ("passages",):
                pass
            blocks = [out] if "passages" in out else [v for v in out.values() if isinstance(v, dict) and "passages" in v]
            for b in blocks[:2]:
                txt, cc = _fmt_passages(b, 3)
                cits_all += cc
                parts.append(_renumber(txt, cits_all, cc))
            if name == "soybean_food_product_developer":
                sp = out["soybean_raw_material_price"]
                parts.append(f"_Raw soybean reference price: ₹{sp['inr_per_qtl']:,.0f}/qtl (₹{sp['inr_per_kg']}/kg) on {sp['date']} — {sp['source']}._")
    text = "\n\n".join(p for p in parts if p)
    text += "\n\n---\n_Offline evidence mode: add `ANTHROPIC_API_KEY` to `.env` for synthesised, conversational answers. Nothing above is invented — it is retrieved text and model output._"
    for i in range(0, len(text), 400):
        yield {"type": "text", "delta": text[i:i + 400]}
        await asyncio.sleep(0)
    if cits_all:
        yield {"type": "citations", "items": cits_all}
    yield {"type": "done", "mode": "offline"}


def _renumber(txt: str, all_cits: list, local: list) -> str:
    # local citation [k] → global index in all_cits
    offset = len(all_cits) - len(local)
    for k in range(len(local), 0, -1):
        txt = txt.replace(f"[{k}]", f"[{k + offset}]")
    return txt
