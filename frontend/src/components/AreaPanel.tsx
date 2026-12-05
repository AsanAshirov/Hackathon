import { useEffect, useMemo, useState } from "react";
import { Area, AreaChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Bundle, PixelStats, Prediction } from "../lib/data";
import { areaPixels, interp, maxCanopyPp, predictCells } from "../lib/data";
import { SEL_COLORS, cellsIn, summarize, type AreaSummary, type Selection } from "../lib/area";
import { ACTION_COLORS, fmt } from "../lib/colors";
import { Note } from "./ui";

type Row = { label: string; get: (s: AreaSummary, px?: PixelStats | null) => number; f: (v: number) => string; diff?: (v: number) => string; hint?: string; better?: "low" | "high" };

const SURFACE_COLORS: Record<string, string> = { built_up: "#8a8478", bare_or_mixed: "#d6c7a1", vegetated: "#3a8f4f" };

export default function AreaPanel({ b, selections, onRemove, onClear, onRename }: {
  b: Bundle; selections: Selection[]; onRemove: (id: string) => void; onClear: () => void; onRename: (id: string, name: string) => void;
}) {
  const dates = b.meta.scenes.map((s) => s.date);
  const [before, setBefore] = useState(dates[0]);
  const [after, setAfter] = useState(b.meta.core_dates[b.meta.core_dates.length - 1]);
  const [pixels, setPixels] = useState<Record<string, PixelStats | null>>({});
  const [pp, setPp] = useState(10);
  const [preds, setPreds] = useState<Record<string, Prediction | null>>({});

  const areas = useMemo(() => selections.map((s) => ({ sel: s, sum: summarize(b, cellsIn(b, s.ring)) })), [b, selections]);

  useEffect(() => {
    let live = true;
    Promise.all(selections.map(async (s) => [s.id, await areaPixels(b, s.ring)] as const)).then((r) => live && setPixels(Object.fromEntries(r)));
    return () => { live = false; };
  }, [b, selections]);
  useEffect(() => {
    let live = true;
    const t = setTimeout(() => Promise.all(areas.map(async (a) => [a.sel.id, await predictCells(b, a.sum.cellIds, pp)] as const)).then((r) => live && setPreds(Object.fromEntries(r))), 150);
    return () => { live = false; clearTimeout(t); };
  }, [b, areas, pp]);

  const px = (id: string, d: string) => pixels[id]?.dates[d];
  const med = (a: (typeof areas)[number], d: string) => px(a.sel.id, d)?.median ?? a.sum.byDate[d]?.median;
  const p90 = (a: (typeof areas)[number], d: string) => px(a.sel.id, d)?.p90 ?? a.sum.byDate[d]?.p90;
  const hasPx = areas.some((a) => pixels[a.sel.id]);

  const rows: Row[] = [
    { label: "Area", get: (s) => s.area_km2, f: (v) => fmt.km2(v, 2), diff: (v) => `${v > 0 ? "+" : ""}${v.toFixed(2)}` },
    { label: `Median LST · ${fmt.dateShort(after)}`, get: (s) => NaN, f: fmt.c, diff: fmt.dc, better: "low" },
    { label: `P90 LST · ${fmt.dateShort(after)}`, get: (s) => NaN, f: fmt.c, diff: fmt.dc, better: "low" },
    { label: "Mean LST, core summer", get: (s) => s.lst_core_mean, f: fmt.c, diff: fmt.dc, better: "low" },
    { label: "vs city median", get: (s) => s.anomaly_urban, f: fmt.dc, diff: fmt.dc, better: "low" },
    { label: "vs green reference", get: (s) => s.anomaly_green, f: fmt.dc, diff: fmt.dc, better: "low" },
    { label: "Persistent hotspot", get: (s) => s.hotspot_share, f: (v) => fmt.pct(v), diff: (v) => `${v > 0 ? "+" : ""}${(v * 100).toFixed(0)} pp`, better: "low" },
    { label: "Hot on dates (avg)", get: (s) => s.hot_freq, f: (v) => fmt.pct(v), diff: (v) => `${v > 0 ? "+" : ""}${(v * 100).toFixed(0)} pp`, better: "low" },
    { label: "NDVI (vegetation)", get: (s) => s.ndvi, f: (v) => v.toFixed(2), diff: (v) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`, better: "high" },
    { label: "NDBI (built-up)", get: (s) => s.ndbi, f: (v) => v.toFixed(2), diff: (v) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`, better: "low" },
    { label: "Building density", get: (s) => s.building_density, f: (v) => fmt.pct(v), diff: (v) => `${v > 0 ? "+" : ""}${(v * 100).toFixed(0)} pp` },
    { label: "Tree canopy", get: (s) => s.canopy, f: (v) => fmt.pct(v), diff: (v) => `${v > 0 ? "+" : ""}${(v * 100).toFixed(0)} pp`, better: "high" },
    { label: "Distance to green space", get: (s) => s.park_dist_m, f: (v) => `${Math.round(v)} m`, diff: (v) => `${v > 0 ? "+" : ""}${Math.round(v)} m`, better: "low" },
    { label: "Population", get: (s) => s.population, f: (v) => fmt.int(Math.round(v)), diff: (v) => `${v > 0 ? "+" : ""}${fmt.int(Math.round(v))}` },
    { label: "Priority score", get: (s) => s.priority, f: (v) => `${v.toFixed(0)}/100`, diff: (v) => `${v > 0 ? "+" : ""}${v.toFixed(0)}`, better: "low" },
  ];
  const value = (r: Row, a: (typeof areas)[number]) => r.label.startsWith("Median LST") ? med(a, after) : r.label.startsWith("P90 LST") ? p90(a, after) : r.get(a.sum);

  const series = dates.map((d) => ({ date: `${fmt.dateShort(d)} ${d.slice(2, 4)}`, city: b.meta.scenes.find((s) => s.date === d)!.city_median_c, ...Object.fromEntries(areas.map((a) => [a.sel.id, med(a, d)])) }));
  const [lo, hi] = b.meta.lst_domain_c;
  const hist = Array.from({ length: hi - lo }, (_, i) => {
    const row: Record<string, number> = { t: lo + i };
    for (const a of areas) {
      const h = px(a.sel.id, after)?.hist;
      if (h) { const tot = h.reduce((s, v) => s + v, 0) || 1; row[a.sel.id] = (h[i] / tot) * 100; }
      else { const v = a.sum.values; row[a.sel.id] = (v.filter((x) => x >= lo + i && x < lo + i + 1).length / (v.length || 1)) * 100; }
    }
    return row;
  });

  const exportCsv = () => {
    const head = ["metric", ...areas.map((a) => `${a.sel.id}: ${a.sel.name}`)];
    const lines = [head, ...rows.map((r) => [r.label, ...areas.map((a) => String(value(r, a)))]), ...dates.map((d) => [`Median LST ${d}`, ...areas.map((a) => String(med(a, d)))])];
    const blob = new Blob([lines.map((l) => l.map((c) => `"${c.replace(/"/g, '""')}"`).join(",")).join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob); const el = document.createElement("a"); el.href = url; el.download = "tashkent-lst-area-comparison.csv"; el.click(); URL.revokeObjectURL(url);
  };

  const A = areas[0], B = areas[1];
  return (
    <aside className="pointer-events-auto flex h-full w-[420px] flex-col overflow-hidden rounded-2xl bg-white/97 shadow-2xl ring-1 ring-black/5 backdrop-blur">
      <header className="border-b border-ink-100 p-4">
        <div className="flex items-start justify-between">
          <div>
            <div className="text-[11px] font-medium uppercase tracking-wide text-ink-500">{areas.length > 1 ? "Area comparison" : "Selected area"}</div>
            <h2 className="text-lg font-semibold tracking-tight text-ink-900">{areas.length > 1 ? `${A.sel.name} vs ${B.sel.name}` : A.sel.name}</h2>
          </div>
          <div className="flex gap-1">
            <button onClick={exportCsv} className="rounded-md px-2 py-1 text-[11px] font-medium text-ink-600 ring-1 ring-ink-200 hover:bg-ink-100">Export CSV</button>
            <button onClick={onClear} className="rounded-md px-2 py-1 text-[11px] font-medium text-ink-600 ring-1 ring-ink-200 hover:bg-ink-100">Clear</button>
          </div>
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          {areas.map((a) => (
            <div key={a.sel.id} className="flex items-center gap-1.5 rounded-full py-0.5 pl-0.5 pr-2 text-[12px] ring-1 ring-ink-200">
              <span className="grid size-5 place-items-center rounded-full text-[11px] font-bold text-white" style={{ background: SEL_COLORS[a.sel.id] }}>{a.sel.id}</span>
              <input value={a.sel.name} onChange={(e) => onRename(a.sel.id, e.target.value)} className="w-28 bg-transparent text-ink-800 outline-none" />
              <span className="font-mono text-[10.5px] text-ink-500">{a.sum.area_km2.toFixed(1)} km²</span>
              <button onClick={() => onRemove(a.sel.id)} className="text-ink-400 hover:text-ink-900" aria-label={`Remove ${a.sel.id}`}>✕</button>
            </div>
          ))}
          {areas.length < 2 && <span className="self-center text-[11px] text-ink-500">Draw a second area to compare</span>}
        </div>
      </header>

      <div className="flex-1 space-y-5 overflow-y-auto p-4">
        {areas.some((a) => a.sum.n === 0) && <p className="rounded-lg bg-amber-50 p-2 text-[12px] text-amber-900 ring-1 ring-amber-200">An area is too small or outside the city: no 300 m cells inside it.</p>}

        {/* before / after */}
        <section className="rounded-xl bg-ink-50 p-3 ring-1 ring-ink-200/70">
          <div className="flex items-center gap-2 text-[12px]">
            <span className="font-semibold text-ink-900">Before / after</span>
            <select value={before} onChange={(e) => setBefore(e.target.value)} className="ml-auto rounded-md bg-white px-1.5 py-1 ring-1 ring-ink-200">{dates.map((d) => <option key={d} value={d}>{fmt.date(d)}</option>)}</select>
            <span className="text-ink-400">→</span>
            <select value={after} onChange={(e) => setAfter(e.target.value)} className="rounded-md bg-white px-1.5 py-1 ring-1 ring-ink-200">{dates.map((d) => <option key={d} value={d}>{fmt.date(d)}</option>)}</select>
          </div>
          <div className="mt-2 space-y-1.5">
            {areas.map((a) => {
              const m0 = med(a, before), m1 = med(a, after);
              const city0 = b.meta.scenes.find((s) => s.date === before)!.city_median_c, city1 = b.meta.scenes.find((s) => s.date === after)!.city_median_c;
              const rel0 = m0 - city0, rel1 = m1 - city1;
              return (
                <div key={a.sel.id} className="grid grid-cols-[22px_1fr_auto] items-center gap-2 text-[12px] tabular-nums">
                  <span className="grid size-5 place-items-center rounded-full text-[10px] font-bold text-white" style={{ background: SEL_COLORS[a.sel.id] }}>{a.sel.id}</span>
                  <span className="font-mono text-ink-800">{fmt.c(m0)} → {fmt.c(m1)} <span className={m1 - m0 > 0 ? "text-heat-700" : "text-cyan-800"}>({fmt.dc(m1 - m0)})</span></span>
                  <span className="text-right font-mono text-[11px] text-ink-500" title="change relative to the city median: removes the weather difference between dates">rel. city {fmt.dc(rel1 - rel0)}</span>
                </div>
              );
            })}
          </div>
          <Note>Raw change mixes in weather; "rel. city" subtracts the city-wide change, so it shows whether the area itself got hotter.</Note>
        </section>

        {/* metrics table */}
        <section>
          <table className="w-full text-[12px] tabular-nums">
            <thead>
              <tr className="text-[10.5px] uppercase tracking-wide text-ink-500">
                <th className="py-1 text-left font-medium">Metric</th>
                {areas.map((a) => <th key={a.sel.id} className="text-right font-semibold" style={{ color: SEL_COLORS[a.sel.id] }}>{a.sel.id}</th>)}
                {B && <th className="text-right font-medium">B − A</th>}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const va = value(r, A), vb = B ? value(r, B) : NaN, d = vb - va;
                const good = r.better && B && Math.abs(d) > 1e-9 ? (r.better === "low" ? d < 0 : d > 0) : null;
                return (
                  <tr key={r.label} className="border-t border-ink-100">
                    <td className="py-1.5 text-ink-700">{r.label}</td>
                    {areas.map((a) => <td key={a.sel.id} className="text-right font-mono text-ink-900">{Number.isFinite(value(r, a)) ? r.f(value(r, a)) : "—"}</td>)}
                    {B && <td className={`text-right font-mono ${good == null ? "text-ink-500" : good ? "text-emerald-700" : "text-heat-700"}`}>{Number.isFinite(d) && r.diff ? r.diff(d) : "—"}</td>}
                  </tr>
                );
              })}
            </tbody>
          </table>
          <Note>{hasPx ? "Median/P90 from 30 m pixels (API); other rows from 300 m cells." : "All values from 300 m cells (API offline: pixel statistics unavailable)."} Green/red in B − A: B is cooler/greener (better) or hotter (worse).</Note>
        </section>

        {/* time series */}
        <section>
          <div className="mb-1 flex items-baseline justify-between text-[12px]"><span className="font-semibold text-ink-900">Median LST by date</span><span className="text-ink-500">dashed = city median</span></div>
          <div className="-ml-2 h-36">
            <ResponsiveContainer>
              <LineChart data={series} margin={{ top: 6, right: 8, bottom: 0, left: 0 }}>
                <CartesianGrid stroke="#eeede8" vertical={false} />
                <XAxis dataKey="date" tick={{ fontSize: 9 }} interval={0} />
                <YAxis tick={{ fontSize: 10 }} width={34} domain={[(m: number) => Math.floor(m - 1), (m: number) => Math.ceil(m + 1)]} tickFormatter={(v: number) => `${v.toFixed(0)}°`} />
                <Tooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)} °C` : String(v))} />
                <Line dataKey="city" name="City" stroke="#a8a49a" strokeDasharray="3 3" dot={false} isAnimationActive={false} />
                {areas.map((a) => <Line key={a.sel.id} dataKey={a.sel.id} name={a.sel.name} stroke={SEL_COLORS[a.sel.id]} strokeWidth={2.2} dot={{ r: 2.5 }} isAnimationActive={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* distribution */}
        <section>
          <div className="mb-1 flex items-baseline justify-between text-[12px]"><span className="font-semibold text-ink-900">LST distribution · {fmt.dateShort(after)}</span><span className="text-ink-500">% of {hasPx ? "pixels" : "cells"} per °C</span></div>
          <div className="-ml-2 h-32">
            <ResponsiveContainer>
              <AreaChart data={hist} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
                <XAxis dataKey="t" tick={{ fontSize: 10 }} tickFormatter={(v: number) => `${v}°`} interval={4} />
                <YAxis tick={{ fontSize: 10 }} width={30} unit="%" />
                <Tooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)}%` : String(v))} labelFormatter={(l) => `${l}–${Number(l) + 1} °C`} />
                {areas.map((a) => <Area key={a.sel.id} dataKey={a.sel.id} name={a.sel.name} type="step" stroke={SEL_COLORS[a.sel.id]} fill={SEL_COLORS[a.sel.id]} fillOpacity={0.18} isAnimationActive={false} />)}
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* composition */}
        <section className="space-y-2">
          <div className="text-[12px] font-semibold text-ink-900">Surface and priority mix</div>
          {areas.map((a) => (
            <div key={a.sel.id} className="space-y-1">
              <Stack label={`${a.sel.id} surface`} parts={a.sum.surfaces} colors={SURFACE_COLORS} n={a.sum.n} />
              <Stack label={`${a.sel.id} priority`} parts={a.sum.actions} colors={{ ...ACTION_COLORS, low: "#e3e1db" }} n={a.sum.n} />
            </div>
          ))}
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-[10.5px] text-ink-500">
            {Object.entries(SURFACE_COLORS).map(([k, c]) => <span key={k} className="inline-flex items-center gap-1"><span className="size-2 rounded-sm" style={{ background: c }} />{k.replace(/_/g, " ")}</span>)}
            <span className="inline-flex items-center gap-1"><span className="size-2 rounded-sm" style={{ background: ACTION_COLORS.act_first }} />act first</span>
            <span className="inline-flex items-center gap-1"><span className="size-2 rounded-sm" style={{ background: ACTION_COLORS.survey_non_green }} />survey</span>
            <span className="inline-flex items-center gap-1"><span className="size-2 rounded-sm" style={{ background: ACTION_COLORS.monitor }} />monitor</span>
          </div>
        </section>

        {/* what-if */}
        <section className="rounded-xl bg-emerald-50/70 p-3 ring-1 ring-emerald-200">
          <div className="flex items-baseline justify-between"><span className="text-[12px] font-semibold text-emerald-950">What if tree canopy increased here?</span><span className="font-mono text-[12px] text-emerald-900">canopy +{pp} pp</span></div>
          <input type="range" min={0} max={maxCanopyPp(b)} step={5} value={pp} onChange={(e) => setPp(+e.target.value)} className="mt-2 w-full accent-emerald-700" />
          <div className="mt-1 space-y-1">
            {areas.map((a) => {
              const pr = preds[a.sel.id];
              const d = pr ? pr.lst_delta_c : interp(b.whatif.steps, a.sum.whatif, pp);
              return (
                <div key={a.sel.id} className="flex items-baseline gap-2 text-[12px]">
                  <span className="grid size-5 place-items-center rounded-full text-[10px] font-bold text-white" style={{ background: SEL_COLORS[a.sel.id] }}>{a.sel.id}</span>
                  <span className="whitespace-nowrap font-mono text-lg tabular-nums text-emerald-900">{fmt.dc(d)}</span>
                  <span className="text-emerald-900/70">→ {fmt.c(a.sum.lst_core_mean + d)} mean surface temp.</span>
                </div>
              );
            })}
          </div>
          <p className="mt-1.5 text-[10.5px] leading-snug text-emerald-950/70">Model-implied association, not a forecast · model: {Object.values(preds)[0]?.model.name ?? b.drivers.model.name}. Canopy is added only where it fits (not on buildings or water); +pp = percentage points of the area. Surface cooling, not air temperature.</p>
        </section>
      </div>
    </aside>
  );
}

function Stack({ label, parts, colors, n }: { label: string; parts: Record<string, number>; colors: Record<string, string>; n: number }) {
  return (
    <div className="grid grid-cols-[78px_1fr] items-center gap-2 text-[11px]">
      <span className="text-ink-600">{label}</span>
      <div className="flex h-3 overflow-hidden rounded-full bg-ink-100">
        {Object.entries(parts).sort().map(([k, v]) => <div key={k} title={`${k.replace(/_/g, " ")}: ${fmt.pct(v / (n || 1))}`} style={{ width: `${(v / (n || 1)) * 100}%`, background: colors[k] ?? "#ccc" }} />)}
      </div>
    </div>
  );
}
