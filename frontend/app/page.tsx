"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Message, { type UIMessage } from "@/components/Message";
import { getHealth, streamChat, type ChatTurn, type Health } from "@/lib/api";

const SUGGESTIONS = [
  { title: "Analyse Indian soybean mandi price trends", hint: "Seasonality, spreads and volatility" },
  { title: "Explain soybean protein at a molecular level", hint: "Glycinin, β-conglycinin and structure" },
  { title: "Help me develop a high-protein soybean snack", hint: "Formulation, process and cost" },
  { title: "Forecast soybean prices for the next 15 days", hint: "Model forecast with uncertainty bands" },
];

const uid = () => Math.random().toString(36).slice(2, 10);

export default function Home() {
  const [messages, setMessages] = useState<UIMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [health, setHealth] = useState<Health | null | undefined>(undefined);
  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const stickRef = useRef(true);

  useEffect(() => { getHealth().then(setHealth); }, []);

  useEffect(() => {
    const onScroll = () => {
      stickRef.current = window.innerHeight + window.scrollY >= document.body.scrollHeight - 120;
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (stickRef.current) endRef.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  useEffect(() => {
    const ta = taRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 200)}px`;
  }, [input]);

  const patch = (id: string, fn: (m: UIMessage) => UIMessage) =>
    setMessages((ms) => ms.map((m) => (m.id === id ? fn(m) : m)));

  const send = useCallback(async (text: string) => {
    const q = text.trim();
    if (!q || busy) return;
    const user: UIMessage = { id: uid(), role: "user", content: q };
    const bot: UIMessage = { id: uid(), role: "assistant", content: "", tools: [], pending: true };
    const history: ChatTurn[] = [...messages, user]
      .filter((m) => m.content && !m.error)
      .map((m) => ({ role: m.role, content: m.content }));
    setMessages((ms) => [...ms, user, bot]);
    setInput("");
    setBusy(true);
    stickRef.current = true;
    const ac = new AbortController();
    abortRef.current = ac;
    try {
      for await (const ev of streamChat(history, ac.signal)) {
        switch (ev.type) {
          case "text": patch(bot.id, (m) => ({ ...m, content: m.content + ev.delta })); break;
          case "tool": patch(bot.id, (m) => ({ ...m, tools: [...(m.tools ?? []), ev.name], status: "Using tools" })); break;
          case "status": patch(bot.id, (m) => ({ ...m, status: ev.text })); break;
          case "forecast": patch(bot.id, (m) => ({ ...m, forecast: ev.data })); break;
          case "citations": patch(bot.id, (m) => ({ ...m, citations: ev.items })); break;
          case "error_note": patch(bot.id, (m) => ({ ...m, note: ev.message })); break;
          case "error": patch(bot.id, (m) => ({ ...m, error: ev.message })); break;
          case "done": patch(bot.id, (m) => ({ ...m, mode: ev.mode })); break;
        }
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError") {
        patch(bot.id, (m) => ({ ...m, error: `Could not reach the Kaikau SOYA server (${(e as Error).message}). Is the backend running?` }));
      }
    } finally {
      patch(bot.id, (m) => ({ ...m, pending: false, content: m.content.trim() }));
      setBusy(false);
      abortRef.current = null;
      taRef.current?.focus();
    }
  }, [busy, messages]);

  const stop = () => abortRef.current?.abort();
  const reset = () => { stop(); setMessages([]); setInput(""); taRef.current?.focus(); };
  const empty = messages.length === 0;

  return (
    <div className="flex min-h-dvh flex-col">
      {/* header */}
      <header className="sticky top-0 z-20 border-b border-line/80 bg-paper/85 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-3xl items-center justify-between px-4">
          <button onClick={reset} className="flex items-center gap-2.5" aria-label="Kaikau SOYA home">
            <img src="/kaikau-logo-256.png" alt="Kaikau" className="h-8 w-8 rounded-[10px]" />
            <span className="text-[15px] font-semibold tracking-tight">
              Kaikau <span className="text-kaikau-600">SOYA</span>
            </span>
          </button>
          <div className="flex items-center gap-2">
            {health === undefined && (
              <span title="The free server sleeps when idle; waking it can take up to a minute"
                className="hidden rounded-full bg-kaikau-50 px-2.5 py-1 text-[11px] font-medium text-kaikau-700 sm:inline-flex">
                Waking server…
              </span>
            )}
            {health !== undefined && (
              <span title={health?.llm.available ? `Model: ${health.llm.model}` : "No LLM key configured — answers show retrieved evidence and model outputs directly"}
                className={`hidden rounded-full px-2.5 py-1 text-[11px] font-medium sm:inline-flex ${
                  health === null ? "bg-red-50 text-red-700" : health.llm.available ? "bg-emerald-50 text-emerald-700" : "bg-amber-50 text-amber-800"}`}>
                {health === null ? "Server offline" : health.llm.available ? "AI online" : "Evidence mode"}
              </span>
            )}
            {!empty && (
              <button onClick={reset}
                className="rounded-full border border-line bg-white px-3 py-1.5 text-xs font-medium text-ink-soft transition hover:border-kaikau-300 hover:text-kaikau-700">
                + New chat
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-3xl flex-1 px-4">
        {empty ? (
          <section className="flex min-h-[calc(100dvh-14rem)] flex-col items-center justify-center py-10 text-center">
            <img src="/kaikau-logo-256.png" alt="Kaikau logo" className="h-16 w-16 rounded-2xl shadow-[0_10px_30px_-10px_rgba(166,93,229,.6)]" />
            <h1 className="mt-5 text-3xl font-semibold tracking-tight sm:text-4xl">
              Kaikau <span className="text-kaikau-500">SOYA</span>
            </h1>
            <p className="mt-3 max-w-md text-[15px] leading-relaxed text-ink-soft">
              Your intelligent companion for soybean science, market intelligence and food innovation.
            </p>
            <div className="mt-9 grid w-full gap-2.5 sm:grid-cols-2">
              {SUGGESTIONS.map((s) => (
                <button key={s.title} onClick={() => send(s.title)}
                  className="group rounded-2xl border border-line bg-white px-4 py-3.5 text-left transition hover:-translate-y-px hover:border-kaikau-300 hover:shadow-[0_6px_20px_-12px_rgba(118,52,173,.45)]">
                  <div className="text-sm font-medium text-ink group-hover:text-kaikau-700">{s.title}</div>
                  <div className="mt-0.5 text-xs text-ink-faint">{s.hint}</div>
                </button>
              ))}
            </div>
          </section>
        ) : (
          <div className="space-y-7 py-8">
            {messages.map((m) => <Message key={m.id} m={m} />)}
            <div ref={endRef} className="h-2" />
          </div>
        )}
      </main>

      {/* composer */}
      <div className="sticky bottom-0 z-10 bg-gradient-to-t from-paper via-paper to-paper/0 pb-4 pt-6">
        <form className="mx-auto max-w-3xl px-4" onSubmit={(e) => { e.preventDefault(); send(input); }}>
          <div className="composer-shadow flex items-end gap-2 rounded-2xl border border-line bg-white p-2 pl-4 focus-within:border-kaikau-300">
            <textarea
              ref={taRef} value={input} rows={1} maxLength={12000}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(input); } }}
              placeholder="Ask about soybean science, prices or product ideas…"
              aria-label="Message Kaikau SOYA"
              className="max-h-[200px] flex-1 resize-none bg-transparent py-2 text-[0.95rem] leading-6 outline-none placeholder:text-ink-faint"
            />
            {busy ? (
              <button type="button" onClick={stop} aria-label="Stop generating"
                className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-ink text-white transition hover:bg-ink-soft">
                <span className="h-3 w-3 rounded-[3px] bg-white" />
              </button>
            ) : (
              <button type="submit" disabled={!input.trim()} aria-label="Send"
                className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-kaikau-500 text-white transition hover:bg-kaikau-600 disabled:bg-kaikau-200">
                <svg viewBox="0 0 20 20" className="h-4 w-4" fill="currentColor"><path d="M10 3.5l5.5 5.5-1.4 1.4L11 7.3V16.5H9V7.3L5.9 10.4 4.5 9z" /></svg>
              </button>
            )}
          </div>
          <p className="mt-2 text-center text-[11px] text-ink-faint">
            Prices are historical (latest report data), not live. Forecasts are uncertain — verify before trading decisions.
          </p>
        </form>
      </div>
    </div>
  );
}
