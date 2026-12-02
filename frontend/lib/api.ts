// Client for the Kaikau SOYA FastAPI backend (Server-Sent Events over POST).

// Hosted API (Render). Used when NEXT_PUBLIC_API_URL is not set and the page is not served from localhost.
const HOSTED_API = "https://kaikau-soya-api.onrender.com";

function resolveApiUrl(): string {
  const env = process.env.NEXT_PUBLIC_API_URL;
  if (env) return env.replace(/\/$/, "");
  if (typeof window !== "undefined" && !["localhost", "127.0.0.1"].includes(window.location.hostname)) return HOSTED_API;
  return "http://localhost:8000";
}

export const apiUrl = () => resolveApiUrl();

export type Citation = {
  label: string;
  type?: string;
  url?: string | null;
  doi?: string | null;
  year?: number | null;
  verified?: boolean | null;
  title?: string;
};

export type Anchor = {
  key: string; model: string; point: number; lo80: number; hi80: number; lo95: number; hi95: number;
  wf_MAE: number; skill_vs_naive_pct: number;
};

export type Forecast = {
  market: string;
  unit: string;
  horizon_days: number;
  last_observation: { date: string; price: number; source: string };
  anchors: Record<string, Anchor>;
  path: { date: string; point: number; lo80?: number; hi80?: number; lo95?: number; hi95?: number; anchor?: string | null }[];
  history: { date: string; price: number; source?: string }[];
  disclosures: string[];
  market_note?: string;
  model_version?: string;
};

export type AgentEvent =
  | { type: "status"; text: string }
  | { type: "tool"; name: string; input: Record<string, unknown> }
  | { type: "forecast"; data: Forecast }
  | { type: "citations"; items: Citation[] }
  | { type: "text"; delta: string }
  | { type: "error_note"; message: string }
  | { type: "error"; message: string }
  | { type: "done"; mode: string; model?: string };

export type ChatTurn = { role: "user" | "assistant"; content: string };

export async function* streamChat(messages: ChatTurn[], signal: AbortSignal): AsyncGenerator<AgentEvent> {
  const res = await fetch(`${apiUrl()}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ messages }),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = `${res.status} ${res.statusText}`;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buf.indexOf("\n\n")) !== -1) {
      const chunk = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      for (const line of chunk.split("\n")) {
        if (line.startsWith("data: ")) {
          try { yield JSON.parse(line.slice(6)) as AgentEvent; } catch { /* ignore malformed line */ }
        }
      }
    }
  }
}

export type Health = { llm: { available: boolean; model: string | null; mode: string } };

// The free Render instance sleeps when idle and needs up to ~60 s to wake, so keep trying for ~2 minutes.
export async function getHealth(attempts = 8): Promise<Health | null> {
  for (let i = 0; i < attempts; i++) {
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 20000);
      const r = await fetch(`${apiUrl()}/api/health`, { cache: "no-store", signal: ctrl.signal });
      clearTimeout(t);
      if (r.ok) return await r.json();
    } catch { /* asleep or unreachable — retry */ }
    await new Promise((res) => setTimeout(res, 5000));
  }
  return null;
}

export const TOOL_LABELS: Record<string, string> = {
  soybean_scientific_research: "Searching soybean research",
  soybean_price_forecast: "Running price forecast",
  mandi_market_analysis: "Analysing mandi data",
  soybean_nutrition_analyzer: "Analysing nutrition",
  soybean_ingredient_explorer: "Exploring ingredients",
  soybean_food_product_developer: "Developing product concept",
  soybean_processing_advisor: "Reviewing processing science",
  soybean_cost_calculator: "Calculating costs",
  soybean_research_citations: "Finding papers",
  soybean_market_explainer: "Explaining market drivers",
};
