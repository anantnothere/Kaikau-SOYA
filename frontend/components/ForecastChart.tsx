"use client";

import {
  Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import type { Forecast } from "@/lib/api";

const inr = (v: number) => `₹${Math.round(v).toLocaleString("en-IN")}`;

type Row = {
  date: string; actual?: number; bridged?: number; point?: number;
  band95?: [number, number]; band80?: [number, number];
};

export default function ForecastChart({ f }: { f: Forecast }) {
  const rows: Row[] = f.history.map((h) =>
    h.source === "bridged_interpolation" ? { date: h.date, bridged: h.price } : { date: h.date, actual: h.price });
  // connect the bridged segment to its neighbours so the line is continuous
  rows.forEach((r, i) => {
    if (r.bridged !== undefined) {
      if (rows[i - 1]?.actual !== undefined) rows[i - 1].bridged = rows[i - 1].actual;
      if (rows[i + 1]?.actual !== undefined) rows[i + 1].bridged = rows[i + 1].actual;
    }
  });
  const last = f.last_observation;
  const lastRow = rows.find((r) => r.date === last.date);
  if (lastRow) { lastRow.point = last.price; lastRow.band80 = [last.price, last.price]; lastRow.band95 = [last.price, last.price]; }
  for (const p of f.path) {
    rows.push({
      date: p.date, point: p.point,
      band80: p.lo80 !== undefined && p.hi80 !== undefined ? [p.lo80, p.hi80] : undefined,
      band95: p.lo95 !== undefined && p.hi95 !== undefined ? [p.lo95, p.hi95] : undefined,
    });
  }
  const end = f.path[f.path.length - 1];
  const anchors = Object.values(f.anchors);
  const shown = anchors.filter((a) => ({ "1d": 1, "7d": 7, "15d": 15, "30d": 30 } as Record<string, number>)[a.key] <= Math.max(f.horizon_days, 1));

  return (
    <figure className="my-3 rounded-2xl border border-line bg-white p-3 sm:p-4 animate-rise">
      <figcaption className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 px-1">
        <div>
          <div className="text-sm font-semibold text-ink">{f.market}</div>
          <div className="text-xs text-ink-faint">
            Last observation {inr(last.price)}/qtl on {last.date} · historical data, not a live price
          </div>
        </div>
        {end && (
          <div className="text-right">
            <div className="text-xs text-ink-faint">{f.horizon_days}-day point forecast</div>
            <div className="text-lg font-semibold text-kaikau-700 tabular-nums">{inr(end.point)}</div>
          </div>
        )}
      </figcaption>

      <div className="mt-2 h-64 w-full sm:h-72">
        <ResponsiveContainer>
          <ComposedChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="#f0ecf5" vertical={false} />
            <XAxis dataKey="date" tick={{ fontSize: 11, fill: "#8a8494" }} tickFormatter={(d: string) => d.slice(5)} minTickGap={28} />
            <YAxis tick={{ fontSize: 11, fill: "#8a8494" }} width={56} domain={["auto", "auto"]}
              tickFormatter={(v: number) => `₹${(v / 1000).toFixed(1)}k`} />
            <Tooltip
              contentStyle={{ borderRadius: 10, border: "1px solid #ebe7f1", fontSize: 12 }}
              formatter={(v: unknown, name: string) => {
                if (Array.isArray(v)) return [`${inr(v[0])} – ${inr(v[1])}`, name];
                return [inr(Number(v)), name];
              }}
            />
            <Area dataKey="band95" name="95% interval" stroke="none" fill="#a65de5" fillOpacity={0.1} isAnimationActive={false} />
            <Area dataKey="band80" name="80% interval" stroke="none" fill="#a65de5" fillOpacity={0.2} isAnimationActive={false} />
            <Line dataKey="actual" name="Historical" stroke="#23202a" strokeWidth={1.6} dot={false} isAnimationActive={false} connectNulls={false} />
            <Line dataKey="bridged" name="Bridged (interpolated)" stroke="#8a8494" strokeDasharray="3 3" strokeWidth={1.3} dot={false} isAnimationActive={false} />
            <Line dataKey="point" name="Forecast" stroke="#8f43d1" strokeWidth={2.2} dot={false} isAnimationActive={false} />
            <ReferenceLine x={last.date} stroke="#c9a0f0" strokeDasharray="4 4" />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-3 overflow-x-auto">
        <table className="w-full text-xs tabular-nums">
          <thead>
            <tr className="text-left text-ink-faint">
              <th className="py-1 pr-3 font-medium">Horizon</th><th className="py-1 pr-3 font-medium">Point</th>
              <th className="py-1 pr-3 font-medium">80% range</th><th className="py-1 pr-3 font-medium">95% range</th>
              <th className="py-1 pr-3 font-medium">Model</th><th className="py-1 font-medium">Backtest MAE</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((a) => (
              <tr key={a.key} className="border-t border-line">
                <td className="py-1.5 pr-3">{a.key}</td>
                <td className="py-1.5 pr-3 font-semibold text-kaikau-800">{inr(a.point)}</td>
                <td className="py-1.5 pr-3">{inr(a.lo80)} – {inr(a.hi80)}</td>
                <td className="py-1.5 pr-3">{inr(a.lo95)} – {inr(a.hi95)}</td>
                <td className="py-1.5 pr-3">{a.model}</td>
                <td className="py-1.5">₹{Math.round(a.wf_MAE)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {f.market_note && <p className="mt-2 text-xs text-ink-soft">{f.market_note}</p>}
      <p className="mt-2 text-[11px] leading-relaxed text-ink-faint">
        Shaded bands are walk-forward error intervals. Dashed grey = days bridged by interpolation to the latest exact quote.
      </p>
    </figure>
  );
}
