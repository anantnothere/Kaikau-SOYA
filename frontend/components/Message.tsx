"use client";

import { useState } from "react";
import ForecastChart from "./ForecastChart";
import Markdown from "./Markdown";
import { TOOL_LABELS, type Citation, type Forecast } from "@/lib/api";

export type UIMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  tools?: string[];
  status?: string;
  forecast?: Forecast;
  citations?: Citation[];
  error?: string;
  note?: string;
  mode?: string;
  pending?: boolean;
};

function Sources({ items }: { items: Citation[] }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mt-4 rounded-xl border border-line bg-white/70">
      <button onClick={() => setOpen(!open)} aria-expanded={open}
        className="flex w-full items-center justify-between px-3.5 py-2.5 text-left text-xs font-medium text-ink-soft hover:text-kaikau-700">
        <span>Sources retrieved · {items.length}</span>
        <span className={`transition-transform ${open ? "rotate-180" : ""}`}>▾</span>
      </button>
      {open && (
        <ol className="space-y-2 border-t border-line px-3.5 py-3 text-xs leading-relaxed text-ink-soft">
          {items.map((c, i) => {
            const href = c.doi ? `https://doi.org/${c.doi}` : c.url || undefined;
            return (
              <li key={i} className="flex gap-2">
                <span className="mt-px shrink-0 rounded bg-kaikau-50 px-1.5 font-mono text-[10px] text-kaikau-700">{i + 1}</span>
                <span>
                  {href ? <a className="hover:text-kaikau-700 hover:underline" href={href} target="_blank" rel="noopener noreferrer">{c.label}</a> : c.label}
                  {c.type && <span className="ml-1 text-ink-faint">· {c.type}</span>}
                  {c.verified === true && <span className="ml-1 text-emerald-600">· DOI verified</span>}
                </span>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}

export default function Message({ m }: { m: UIMessage }) {
  if (m.role === "user") {
    return (
      <div className="flex justify-end animate-rise">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-kaikau-500 px-4 py-2.5 text-[0.95rem] leading-relaxed text-white">
          {m.content}
        </div>
      </div>
    );
  }
  const working = m.pending && !m.content;
  return (
    <div className="flex gap-3 animate-rise">
      <img src="/kaikau-logo-256.png" alt="" className="mt-0.5 h-7 w-7 shrink-0 rounded-lg" />
      <div className="min-w-0 flex-1">
        {!!m.tools?.length && (
          <div className="mb-2 flex flex-wrap gap-1.5">
            {[...new Set(m.tools)].map((t) => (
              <span key={t} className="inline-flex items-center gap-1.5 rounded-full border border-kaikau-100 bg-kaikau-50 px-2.5 py-0.5 text-[11px] font-medium text-kaikau-700">
                <span className="h-1.5 w-1.5 rounded-full bg-kaikau-500" />{TOOL_LABELS[t] ?? t}
              </span>
            ))}
          </div>
        )}
        {m.forecast && <ForecastChart f={m.forecast} />}
        {working && (
          <div className="flex items-center gap-2 py-1.5 text-sm text-ink-faint">
            <span className="flex gap-1">
              {[0, 1, 2].map((i) => (
                <span key={i} className="h-1.5 w-1.5 rounded-full bg-kaikau-400 animate-pulseDot" style={{ animationDelay: `${i * 0.15}s` }} />
              ))}
            </span>
            {m.status || "Thinking"}
          </div>
        )}
        {m.content && <Markdown text={m.content} />}
        {m.note && <p className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800">{m.note}</p>}
        {m.error && <p className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-xs text-red-700">{m.error}</p>}
        {!!m.citations?.length && <Sources items={m.citations} />}
      </div>
    </div>
  );
}
