import type { ReactNode } from "react";
import { TEMP_SEQ, cssGradient, fmt } from "../lib/colors";
import type { Meta } from "../lib/data";

export function Stat({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: "hot" | "cool" }) {
  return (
    <div className="rounded-xl bg-white p-3 ring-1 ring-ink-200/70">
      <div className="text-[11px] font-medium uppercase tracking-wide text-ink-500">{label}</div>
      <div className={`mt-1 font-mono text-xl tabular-nums ${tone === "hot" ? "text-heat-700" : tone === "cool" ? "text-cyan-800" : "text-ink-900"}`}>{value}</div>
      {sub && <div className="mt-0.5 text-[11px] leading-snug text-ink-500">{sub}</div>}
    </div>
  );
}

export function Section({ title, children, aside }: { title: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <section className="space-y-2.5">
      <div className="flex items-baseline justify-between">
        <h3 className="text-[13px] font-semibold text-ink-900">{title}</h3>
        {aside && <span className="text-[11px] text-ink-500">{aside}</span>}
      </div>
      {children}
    </section>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="text-[12px] leading-relaxed text-ink-600">{children}</p>;
}

export function Badge({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "warn" | "ok" | "bad" }) {
  const t = { neutral: "bg-ink-100 text-ink-700", warn: "bg-amber-100 text-amber-900", ok: "bg-emerald-100 text-emerald-900", bad: "bg-rose-100 text-rose-900" }[tone];
  return <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-[11px] font-medium ${t}`}>{children}</span>;
}

const MODE_LEGEND: Record<string, { title: string; stops?: string[]; ticks?: string[]; items?: [string, string][] }> = {
  anomaly: { title: "LST minus this date's city median (°C)", stops: ["#053061", "#4393c3", "#d1e5f0", "#f8f8f7", "#fddbc7", "#d6604d", "#67001f"], ticks: ["≤ −8", "−4", "0", "+4", "≥ +8"] },
  ndvi: { title: "Vegetation (NDVI)", stops: ["#f7f4ea", "#d9e8b8", "#a6d08a", "#6bb36b", "#3a8f4f", "#1d6b3a", "#0b4627"], ticks: ["0", "0.2", "0.4", "≥ 0.7"] },
  persistence: { title: "Hot on what share of summer dates (z ≥ 1)", stops: ["#f6f1e7", "#f3dca0", "#eaa760", "#d06b4a", "#9c3f36", "#5a2620"], ticks: ["0%", "25%", "50%", "≥ 75% persistent", "100%"] },
  priority: { title: "Priority score (∛ heat × exposure × green gap)", stops: ["#f7f5ff", "#e4dcff", "#c4b2fb", "#9b7cf2", "#7144d6", "#4c1d95"], ticks: ["0", "25", "50", "75", "100"] },
};

export function Legend({ meta, date, mode }: { meta: Meta; date: string; mode: string }) {
  const [lo, hi] = meta.lst_domain_c;
  const ticks = [lo, lo + (hi - lo) / 3, lo + (2 * (hi - lo)) / 3, hi].map((t) => Math.round(t));
  const extra = MODE_LEGEND[mode];
  return (
    <div className="w-[300px] rounded-xl bg-white/95 p-3 shadow-lg ring-1 ring-black/5 backdrop-blur">
      {extra && (
        <div className="mb-2.5 border-b border-ink-100 pb-2.5">
          <div className="text-[12px] font-semibold text-ink-900">{extra.title}</div>
          {extra.stops && <><div className="mt-2 h-2.5 rounded-sm" style={{ background: cssGradient(extra.stops) }} />
            <div className="mt-1 flex justify-between font-mono text-[10px] text-ink-600">{extra.ticks!.map((t) => <span key={t}>{t}</span>)}</div></>}
          {extra.items && <div className="mt-1.5 space-y-1">{extra.items.map(([c, l]) => <div key={l} className="flex items-center gap-2 text-[11px] text-ink-700"><span className="h-2.5 w-4 rounded-sm" style={{ background: c }} />{l}</div>)}</div>}
        </div>
      )}
      <div className="text-[12px] font-semibold text-ink-900">Land Surface Temperature (°C)</div>
      <div className="text-[11px] text-ink-500">Landsat 8/9 · {fmt.date(date)} · {meta.overpass_local_time}</div>
      <div className="mt-2 h-2.5 rounded-sm" style={{ background: cssGradient(TEMP_SEQ), opacity: mode === "lst" ? 1 : 0.35 }} />
      <div className="mt-1 flex justify-between font-mono text-[10px] tabular-nums text-ink-600">
        {ticks.map((t, i) => <span key={t}>{i === 0 ? "≤" : i === ticks.length - 1 ? "≥" : ""}{t}</span>)}
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-ink-600">
        <span className="inline-flex items-center gap-1.5"><span className="inline-block h-2.5 w-4 rounded-sm border-[1.5px] border-ink-900 bg-white" />Persistent hotspot</span>
        <span className="inline-flex items-center gap-1.5"><span className="inline-block size-2.5 rounded-full bg-[#7f3b34] ring-2 ring-white" />Expected hot</span>
        <span className="inline-flex items-center gap-1.5"><span className="inline-block size-2.5 rounded-full bg-[#0e7490] ring-2 ring-white" />Expected cool</span>
      </div>
      <p className="mt-2 border-t border-ink-100 pt-2 text-[10.5px] leading-snug text-ink-500">
        Surface temperature of ground, roofs and roads at the satellite overpass — not the air temperature people feel. One fixed scale for every date.
      </p>
    </div>
  );
}
