import { useEffect, useState } from "react";
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Bundle, Prediction } from "../lib/data";
import { maxCanopyPp, predictDistrict } from "../lib/data";
import { fmt, lstColor } from "../lib/colors";
import { Note, Stat } from "./ui";

export default function DistrictDrawer({ b, name, onClose, onCompare }: { b: Bundle; name: string; onClose: () => void; onCompare: () => void }) {
  const f = b.districts.features.find((x) => x.properties.name === name);
  const [pp, setPp] = useState(10);
  const [pred, setPred] = useState<Prediction | null>(null);
  useEffect(() => {
    let live = true;
    const t = setTimeout(() => predictDistrict(b, name, pp).then((r) => live && setPred(r)), 120);
    return () => { live = false; clearTimeout(t); };
  }, [b, name, pp]);
  if (!f) return null;
  const d = f.properties;
  const n = b.districts.features.length;
  const series = b.meta.scenes.map((s) => ({ date: fmt.dateShort(s.date) + " " + s.date.slice(2, 4), median: d.by_date[s.date]?.median, city: s.city_median_c, role: s.role }));
  const sentence = d.anomaly_urban > 0.5 ? "hotter than" : d.anomaly_urban < -0.5 ? "cooler than" : "close to";

  return (
    <aside className="pointer-events-auto flex h-full w-[420px] flex-col overflow-hidden rounded-2xl bg-white/97 shadow-2xl ring-1 ring-black/5 backdrop-blur">
      <header className="flex items-start justify-between border-b border-ink-100 p-4">
        <div>
          <div className="text-[11px] font-medium uppercase tracking-wide text-ink-500">District heat profile</div>
          <h2 className="text-xl font-semibold tracking-tight text-ink-900">{d.name}</h2>
          <div className="mt-0.5 text-[12px] text-ink-500">Rank {d.rank_lst} of {n} by median LST · {d.area_km2.toFixed(0)} km²</div>
        </div>
        <div className="flex items-center gap-1">
        <button onClick={onCompare} className="rounded-md px-2 py-1 text-[11px] font-medium text-indigo-700 ring-1 ring-indigo-200 hover:bg-indigo-50">+ Compare</button>
        <button onClick={onClose} className="rounded-md p-1.5 text-ink-500 hover:bg-ink-100" aria-label="Close">
          <svg width="16" height="16" viewBox="0 0 16 16" stroke="currentColor" strokeWidth="1.6"><path d="M4 4l8 8M12 4l-8 8" /></svg>
        </button>
        </div>
      </header>
      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        <p className="text-[13px] leading-relaxed text-ink-700">
          On summer mornings {d.name}'s surfaces run <b className="font-semibold text-ink-900">{fmt.dc(d.anomaly_urban)}</b> versus the city median —
          {" "}{sentence} the city — and <b className="font-semibold text-heat-700">{fmt.dc(d.anomaly_green)}</b> versus green reference areas.
          {" "}{fmt.pct(d.hotspot_share)} of its land is a persistent hotspot.
        </p>
        <div className="grid grid-cols-2 gap-2">
          <Stat label="Median LST" value={<span className="inline-flex items-center gap-2"><span className="size-3 rounded-full" style={{ background: lstColor(d.lst_median, b.meta.lst_domain_c) }} />{fmt.c(d.lst_median)}</span>} />
          <Stat label="P90 LST" value={fmt.c(d.lst_p90)} tone="hot" />
          <Stat label="Hotspot area" value={fmt.km2(d.hotspot_area_km2)} sub={`${fmt.pct(d.hotspot_share)} of district`} />
          <Stat label="Mean NDVI" value={d.ndvi_mean.toFixed(2)} sub={`priority avg ${d.priority_mean.toFixed(0)}/100`} />
        </div>
        {d.green?.green_m2 != null && b.meta.research?.green_norm && (
          <div className="grid grid-cols-2 gap-2">
            <Stat label="Public green" value={`${d.green.green_m2.toFixed(1)} m²`} sub={`per resident; norm ${b.meta.research.green_norm.m2[0]}–${b.meta.research.green_norm.m2[1]} m²${d.green.gap_ha ? `, ${fmt.int(Math.round(d.green.gap_ha))} ha short` : ""}`} tone={d.green.green_m2 < b.meta.research.green_norm.m2[0] ? "hot" : undefined} />
            <Stat label="Shade in 10 min" value={fmt.pct(d.green.walk_refuge ?? 0)} sub={`of residents; ${fmt.pct(d.green.near_cooling_park ?? 0)} within 300 m of a park that cools`} />
            {d.green.under5 != null && <Stat label="Most at risk" value={fmt.pct((d.green.under5 ?? 0) + (d.green.over65 ?? 0))} sub={`children under 5 (${fmt.pct(d.green.under5 ?? 0, 1)}) and people 65+ (${fmt.pct(d.green.over65 ?? 0, 1)})`} />}
            <Stat label="3-30-300" value={fmt.pct(d.green.rule_all ?? 0, 1)} sub="of residents meet all three: 3 trees in view, 30% canopy, park within 300 m" />
          </div>
        )}

        <div>
          <div className="mb-1 flex items-baseline justify-between text-[12px]"><span className="font-semibold text-ink-900">Median LST by date</span><span className="text-ink-500">grey = city median</span></div>
          <div className="h-32 -ml-2">
            <ResponsiveContainer>
              <LineChart data={series} margin={{ top: 6, right: 6, bottom: 0, left: 0 }}>
                <XAxis dataKey="date" tick={{ fontSize: 9 }} interval={0} />
                <YAxis tick={{ fontSize: 10 }} width={34} domain={[(m: number) => Math.floor(m - 1), (m: number) => Math.ceil(m + 1)]} tickFormatter={(v: number) => `${v.toFixed(0)}°`} />
                <Tooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)} °C` : String(v))} />
                <Line dataKey="city" stroke="#a1a1aa" strokeDasharray="3 3" dot={false} isAnimationActive={false} />
                <Line dataKey="median" stroke="#b84f47" strokeWidth={2.2} dot={{ r: 2.5 }} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <Note>Both lines move with the weather; what matters is the gap, which stays stable across dates.</Note>
        </div>

        <div className="rounded-xl bg-emerald-50/70 p-3 ring-1 ring-emerald-200">
          <div className="flex items-baseline justify-between">
            <span className="text-[12px] font-semibold text-emerald-950">What if tree canopy increased?</span>
            <span className="font-mono text-[12px] tabular-nums text-emerald-900">canopy +{pp} pp</span>
          </div>
          <input type="range" min={0} max={maxCanopyPp(b)} step={5} value={pp} onChange={(e) => setPp(+e.target.value)} className="mt-2 w-full accent-emerald-700" />
          <div className="mt-1 flex items-baseline gap-2">
            <span className="whitespace-nowrap font-mono text-2xl tabular-nums text-emerald-900">{pred ? fmt.dc(pred.lst_delta_c) : "…"}</span>
            <span className="text-[12px] text-emerald-900/80">mean surface temperature{pred?.interval_c ? ` (range ${fmt.dc(pred.interval_c[0])} to ${fmt.dc(pred.interval_c[1])})` : ""}</span>
          </div>
          <p className="mt-1.5 text-[10.5px] leading-snug text-emerald-950/70">
            {pred?.trees ? `About ${fmt.int(pred.trees)} trees (50 m² crown each). ` : ""}{pred?.label ?? ""} · model: {pred?.model.name ?? pred?.model.kind ?? "—"}. Surface cooling, not air temperature; trees also add shade that LST cannot show.
          </p>
        </div>
        <div className="h-1" />
        <ReferenceStrip b={b} name={name} />
      </div>
    </aside>
  );
}

function ReferenceStrip({ b, name }: { b: Bundle; name: string }) {
  const rows = [...b.districts.features].map((f) => f.properties).sort((a, c) => a.lst_median - c.lst_median);
  const lo = rows[0].lst_median, hi = rows[rows.length - 1].lst_median;
  return (
    <div>
      <div className="mb-1 text-[12px] font-semibold text-ink-900">Where it sits among all districts</div>
      <div className="relative h-8">
        <div className="absolute inset-x-0 top-1/2 h-px bg-ink-200" />
        {rows.map((r) => (
          <div key={r.name} title={`${r.name}: ${r.lst_median.toFixed(1)} °C`}
               className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full ${r.name === name ? "z-10 size-4 ring-2 ring-ink-900" : "size-2.5 opacity-70"}`}
               style={{ left: `${((r.lst_median - lo) / (hi - lo || 1)) * 96 + 2}%`, background: lstColor(r.lst_median, b.meta.lst_domain_c) }} />
        ))}
      </div>
      <div className="flex justify-between font-mono text-[10px] text-ink-500"><span>{lo.toFixed(1)}° coolest</span><span>hottest {hi.toFixed(1)}°</span></div>
    </div>
  );
}
