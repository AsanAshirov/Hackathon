import type { ButtonHTMLAttributes, ReactNode } from "react";
import { TEMP_SEQ, cssGradient, fmt } from "../lib/colors";
import type { Meta } from "../lib/data";
import { useActivePlan } from "../lib/planner";
import { COLUMN_M_PER_C } from "./MapView";
import { useActiveSites } from "../lib/sites";
import { setWebView, useWebView, webLayerFor } from "../lib/webLayers";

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

type ModeLegend = { title: string; stops?: string[]; ticks?: string[]; items?: [string, string][]; note?: string };
const MODE_LEGEND: Record<string, ModeLegend> = {
  anomaly: { title: "LST minus this date's city median (°C)", stops: ["#053061", "#4393c3", "#d1e5f0", "#f8f8f7", "#fddbc7", "#d6604d", "#67001f"], ticks: ["≤ −8", "−4", "0", "+4", "≥ +8"] },
  ndvi: { title: "Vegetation (NDVI)", stops: ["#f7f4ea", "#d9e8b8", "#a6d08a", "#6bb36b", "#3a8f4f", "#1d6b3a", "#0b4627"], ticks: ["0", "0.2", "0.4", "≥ 0.7"] },
  persistence: { title: "Hot on what share of summer dates (z ≥ 1)", stops: ["#f6f1e7", "#f3dca0", "#eaa760", "#d06b4a", "#9c3f36", "#5a2620"], ticks: ["0%", "25%", "50%", "≥ 75% persistent", "100%"] },
  priority: { title: "Priority score (∛ heat × exposure × green gap)", stops: ["#f7f5ff", "#e4dcff", "#c4b2fb", "#9b7cf2", "#7144d6", "#4c1d95"], ticks: ["0", "25", "50", "75", "100"] },
};

export function Legend({ meta, date, mode, is3D }: { meta: Meta; date: string; mode: string; is3D?: boolean }) {
  const [lo, hi] = meta.lst_domain_c;
  const ticks = [lo, lo + (hi - lo) / 3, lo + (2 * (hi - lo)) / 3, hi].map((t) => Math.round(t));
  const wv = useWebView();
  const wl = webLayerFor(meta, mode, wv)?.layer;
  const webMode = mode === "night" || mode === "street";
  const signed = (v: number, i: number, n: number) => `${i === 0 ? "≤ " : i === n - 1 ? "≥ " : ""}${v > 0 ? "+" : ""}${Math.round(v)}`;
  const ends = <T,>(l: T[]) => [l[0], l[Math.floor(l.length / 2)], l[l.length - 1]];
  const extra: ModeLegend | undefined = !wl ? MODE_LEGEND[mode]
    : wv.night === "day_night" && mode === "night"
      ? { title: `Day and night: Landsat ~11:04 and MODIS ~${meta.night_overpass ?? "03:00"}`, items: wl.legend.map((x) => [x.color, x.label ?? String(x.value)] as [string, string]),
          note: "Where hot daytime surfaces also stay warm at night, people get no relief after dark: heat-health measures first. 1 km pixels, summers 2021–2026; uncoloured areas are neither." }
    : mode === "night"
      ? { title: `Night surface temperature vs city median (°C), MODIS ~${meta.night_overpass ?? "03:00"}`, stops: wl.legend.map((x) => x.color),
          ticks: ends(wl.legend).map((x, i) => signed(x.value, i, 3)),
          note: "1 km pixels averaged over the summer nights of 2021–2026: it shows which neighbourhoods stay warm after dark, not single blocks." }
    : wv.street === "street_shade"
      ? { title: "Street level: share of open ground in shade, 10 m", stops: wl.legend.map((x) => x.color), ticks: ["0%", "50%", "100%"],
          note: "Geometric shade of trees (1 m canopy heights) and buildings (approximate heights) for a clear 15 July, from the sun at 10:00, 13:00 and 16:00. Lines: street pieces by shade." }
      : { title: "Street level: modelled surface heat vs city median (°C), 10 m", stops: wl.legend.map((x) => x.color),
          ticks: ends(wl.legend).map((x, i) => signed(x.value, i, 3)),
          note: `${meta.street_level?.wording ?? "Modelled, not measured"}. Lines: street pieces by heat class (hover for shade and priority). Buildings are cut out of the ground layer.` };
  const plan = useActivePlan();
  const sites = useActiveSites();
  return (
    <div className="w-[300px] rounded-xl bg-white/95 p-3 shadow-lg ring-1 ring-black/5 backdrop-blur">
      {mode === "night" && meta.web_layers?.day_night && (
        <div className="mb-2"><Segmented label="Night layer" value={wv.night} onChange={(v) => setWebView({ night: v })}
          options={[{ id: "night", label: "Warm at night" }, { id: "day_night", label: "Day vs night" }] as const} /></div>
      )}
      {mode === "street" && meta.web_layers?.street_shade && (
        <div className="mb-2"><Segmented label="Street layer" value={wv.street} onChange={(v) => setWebView({ street: v })}
          options={[{ id: "street_heat", label: "Heat" }, { id: "street_shade", label: "Shade" }] as const} /></div>
      )}
      {extra && (
        <div className="mb-2.5 border-b border-ink-100 pb-2.5">
          <div className="text-[12px] font-semibold text-ink-900">{extra.title}</div>
          {extra.stops && <><div className="mt-2 h-2.5 rounded-sm" style={{ background: cssGradient(extra.stops) }} />
            <div className="mt-1 flex justify-between font-mono text-[10px] text-ink-600">{extra.ticks!.map((t) => <span key={t}>{t}</span>)}</div></>}
          {extra.items && <div className="mt-1.5 space-y-1">{extra.items.map(([c, l]) => <div key={l} className="flex items-center gap-2 text-[11px] text-ink-700"><span className="h-2.5 w-4 rounded-sm" style={{ background: c }} />{l}</div>)}</div>}
          {extra.note && <p className="mt-1.5 text-[10.5px] leading-snug text-ink-500">{extra.note}</p>}
        </div>
      )}
      {!webMode && <>
        <div className="text-[12px] font-semibold text-ink-900">Land Surface Temperature (°C)</div>
        <div className="text-[11px] text-ink-500">Landsat 8/9 · {fmt.date(date)} · {meta.overpass_local_time}</div>
        <div className="mt-2 h-2.5 rounded-sm" style={{ background: cssGradient(TEMP_SEQ), opacity: mode === "lst" ? 1 : 0.35 }} />
        <div className="mt-1 flex justify-between font-mono text-[10px] tabular-nums text-ink-600">
          {ticks.map((t, i) => <span key={t}>{i === 0 ? "≤" : i === ticks.length - 1 ? "≥" : ""}{t}</span>)}
        </div>
      </>}
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-ink-600">
        <span className="inline-flex items-center gap-1.5"><span className="inline-block h-2.5 w-4 rounded-sm border-[1.5px] border-ink-900 bg-white" />Persistent hotspot</span>
        <span className="inline-flex items-center gap-1.5"><span className="inline-block size-2.5 rounded-full bg-[#7f3b34] ring-2 ring-white" />Expected hot</span>
        <span className="inline-flex items-center gap-1.5"><span className="inline-block size-2.5 rounded-full bg-[#0e7490] ring-2 ring-white" />Expected cool</span>
        {plan && <span className="inline-flex items-center gap-1.5"><span className="inline-block h-2.5 w-4 rounded-sm border-2 border-[#2f8f4e]" style={{ background: plan.after ? "#f1c25f" : "#fff" }} />Planned {plan.res} m cell{plan.after ? ", after planting (modelled)" : ""}</span>}
        {plan && meta.overlays?.plantable && <span className="inline-flex items-center gap-1.5"><Swatch kind="pixels" />Open ground, 30 m (zoom in)</span>}
        {plan?.compare && <span className="inline-flex items-center gap-1.5"><span className="inline-block h-2.5 w-4 rounded-sm bg-ink-700/60" />Hottest-first plan</span>}
        {sites && <span className="inline-flex items-center gap-1.5"><span className="inline-block size-2.5 rounded-full ring-2 ring-white" style={{ background: "#d6604d" }} />{sites.all ? "School, clinic, playground in a planned cell" : "Facility in surroundings hotter than the city"}</span>}
      </div>
      {is3D && (
        <p className="mt-2 border-t border-ink-100 pt-2 text-[11px] leading-snug text-ink-600">
          <b className="font-medium text-ink-800">3D:</b> {mode === "none" || mode === "rgb" || mode === "night" || mode === "street"
            ? <>buildings appear from street zoom{mode === "street" && wv.street === "street_heat" ? ", coloured by the modelled heat at each building" : ", in grey"}.</>
            : <>columns: 300 m cells, {COLUMN_M_PER_C} m per °C hotter than the city median on this date; cells at or below the median stay flat. From street zoom the heat stays on the ground and buildings stand on it in grey.</>}
          {meta.street_level && <> Building heights: {fmt.pct(meta.street_level.height_source_share["osm height"] + meta.street_level.height_source_share["osm levels"])} from OpenStreetMap, {fmt.pct(meta.street_level.height_source_share["ghsl 100 m mean"])} the GHSL 100 m average, {fmt.pct(meta.street_level.height_source_share["default by type"])} a default by building type.</>}
        </p>
      )}
      <p className="mt-2 border-t border-ink-100 pt-2 text-[10.5px] leading-snug text-ink-500">
        {webMode ? "Surface temperature of ground, roofs and roads, not the air temperature people feel." : "Surface temperature of ground, roofs and roads at the satellite overpass — not the air temperature people feel. One fixed scale for every date."}
      </p>
    </div>
  );
}

// ------------------------------------------------------------------ small controls (same look as the map toolbar buttons)
export const selectCls = "h-7 min-w-0 rounded-md bg-white px-1.5 text-[12px] text-ink-800 ring-1 ring-inset ring-ink-200 outline-none hover:bg-ink-50";

export function Btn({ variant = "secondary", active, size = "md", className = "", type = "button", ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "ghost"; active?: boolean; size?: "sm" | "md" }) {
  const look = active || variant === "primary" ? "bg-ink-900 text-white hover:bg-ink-800"
    : variant === "secondary" ? "bg-white text-ink-800 ring-1 ring-inset ring-ink-200 hover:bg-ink-100" : "text-ink-600 hover:bg-ink-100";
  return <button type={type} {...p} className={`inline-flex shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-md font-medium disabled:pointer-events-none disabled:opacity-40 ${size === "sm" ? "h-7 px-2 text-[12px]" : "h-8 px-2.5 text-[12.5px]"} ${look} ${className}`} />;
}

/** One-of-many switch on a grey track. */
export function Segmented<T extends string>({ options, value, onChange, label }: { options: readonly { id: T; label: ReactNode }[]; value: T | null; onChange: (v: T) => void; label: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-md bg-ink-100 p-0.5">
      {options.map((o) => (
        <button key={o.id} type="button" role="radio" aria-checked={value === o.id} onClick={() => onChange(o.id)}
                className={`whitespace-nowrap rounded px-2 py-0.5 text-[11.5px] font-medium ${value === o.id ? "bg-white text-ink-900 shadow-sm" : "text-ink-500 hover:text-ink-900"}`}>{o.label}</button>
      ))}
    </div>
  );
}

/** Thin bar from zero for ranked lists. */
export function Bar({ value, max, color = "#45423b" }: { value: number; max: number; color?: string }) {
  return <span className="block h-1.5 rounded-full bg-ink-200/70"><span className="block h-1.5 rounded-full" style={{ width: `${Math.max(0, Math.min(1, value / (max || 1))) * 100}%`, background: color }} /></span>;
}

// ------------------------------------------------------------------ icons (18 px, 1.5 px stroke) for the task rail and buttons
const svg = (d: ReactNode, size = 18) => <svg width={size} height={size} viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden>{d}</svg>;
export const Icon = {
  overview: svg(<><circle cx="9" cy="9" r="6.5" /><path d="M2.5 9h13M9 2.5c2 2 2.8 4.2 2.8 6.5S11 13.5 9 15.5M9 2.5C7 4.5 6.2 6.7 6.2 9S7 13.5 9 15.5" /></>),
  tree: svg(<><circle cx="9" cy="6" r="3.4" /><circle cx="5.6" cy="9.4" r="2.8" /><circle cx="12.4" cy="9.4" r="2.8" /><path d="M9 10.5V16M6 16h6" /></>),
  park: svg(<><circle cx="6" cy="6.5" r="3" /><path d="M6 9.5V15" /><circle cx="12.5" cy="8" r="2.4" /><path d="M12.5 10.4V15M2.5 15h13" /></>),
  heat: svg(<><path d="M7.5 10.6V3.8a1.5 1.5 0 0 1 3 0v6.8a3.2 3.2 0 1 1-3 0z" /><path d="M9 12.2V7" /><path d="M13.2 4.5h2M13.2 7h1.4" /></>),
  plot: svg(<><path d="M3.5 5.5 9 2.8l5.5 3.4-1.6 8.4-8.2-1.2z" strokeDasharray="2.2 1.6" /><circle cx="3.5" cy="5.5" r="1.1" fill="currentColor" /><circle cx="14.5" cy="6.2" r="1.1" fill="currentColor" /><circle cx="12.9" cy="14.6" r="1.1" fill="currentColor" /></>),
  districts: svg(<><path d="M2.8 4.2 7 2.8l4.2 1.6 4-1.2v10.6l-4 1.4-4.2-1.6-4.2 1.4z" /><path d="M7 2.8v10.8M11.2 4.4v10.8" /></>),
  drivers: svg(<><path d="M3 5h7M13 5h2M3 9h2M8 9h7M3 13h9M15 13h0" /><circle cx="11.5" cy="5" r="1.5" /><circle cx="6.5" cy="9" r="1.5" /><circle cx="13.5" cy="13" r="1.5" /></>),
  priority: svg(<><circle cx="9" cy="9" r="6.5" /><circle cx="9" cy="9" r="3.6" /><circle cx="9" cy="9" r="0.9" fill="currentColor" /></>),
  validation: svg(<><path d="M9 2.5 14.5 4.6v4.1c0 3.2-2.3 5.8-5.5 6.8-3.2-1-5.5-3.6-5.5-6.8V4.6z" /><path d="m6.6 9 1.7 1.7 3.2-3.4" /></>),
  method: svg(<><circle cx="9" cy="9" r="6.5" /><path d="M9 8.2v4.3M9 5.6v.2" /></>),
  collapse: svg(<path d="M11 4.5 6.5 9l4.5 4.5" />),
  expand: svg(<path d="M7 4.5 11.5 9 7 13.5" />),
  download: svg(<path d="M9 3v8.5M5.6 8.3 9 11.7l3.4-3.4M3.5 14.5h11" />, 15),
  rect: svg(<rect x="3" y="4" width="12" height="10" rx="1" strokeDasharray="2.5 1.6" />, 15),
  poly: svg(<><path d="M3.5 5.5 9 2.8l5.5 3.4-1.6 8.4-8.2-1.2z" /><circle cx="3.5" cy="5.5" r="1.1" fill="currentColor" /><circle cx="9" cy="2.8" r="1.1" fill="currentColor" /></>, 15),
};

// ------------------------------------------------------------------ map key of a task panel
export type SwatchKind = "outline" | "fill" | "dot" | "ring" | "pixels" | "line";
export function Swatch({ kind, color = "#18181b" }: { kind: SwatchKind; color?: string }) {
  if (kind === "dot") return <span className="inline-block size-2.5 shrink-0 rounded-full ring-2 ring-white" style={{ background: color }} />;
  if (kind === "ring") return <span className="inline-block size-3 shrink-0 rounded-full border-2" style={{ borderColor: color }} />;
  if (kind === "line") return <span className="inline-block h-[3px] w-4 shrink-0 rounded" style={{ background: color }} />;
  if (kind === "fill") return <span className="inline-block h-2.5 w-4 shrink-0 rounded-sm" style={{ background: color }} />;
  if (kind === "pixels") return (
    <span className="inline-grid h-2.5 w-4 shrink-0 grid-cols-4 gap-px">
      {[1, 0, 1, 1, 0, 1, 1, 0].map((on, i) => <span key={i} style={{ background: on ? "rgba(47,143,78,.75)" : "transparent" }} />)}
    </span>
  );
  return <span className="inline-block h-2.5 w-4 shrink-0 rounded-sm border-2 bg-white" style={{ borderColor: color }} />;
}

/** "What's on the map": one line per symbol a task draws, so nobody has to guess what a square or dot means. */
export function MapKey({ items }: { items: [SwatchKind, string, string, string?][] }) {
  return (
    <details open className="group rounded-md bg-white px-3 py-2 ring-1 ring-inset ring-ink-200">
      <summary className="flex cursor-pointer list-none items-center gap-1.5 text-[12px] font-medium text-ink-800 [&::-webkit-details-marker]:hidden">
        <span className="grid size-4 place-items-center rounded-full border border-ink-400 text-[10px] font-semibold text-ink-600">i</span>
        What's on the map
        <span className="ml-auto text-[11px] font-normal text-ink-400 group-open:hidden">show</span>
      </summary>
      <ul className="mt-2 space-y-1.5">
        {items.map(([kind, title, text, color]) => (
          <li key={title} className="grid grid-cols-[16px_1fr] items-start gap-2 text-[12px] leading-snug">
            <span className="mt-[3px] flex justify-center"><Swatch kind={kind} color={color} /></span>
            <span><span className="font-medium text-ink-900">{title}</span> <span className="text-ink-600">{text}</span></span>
          </li>
        ))}
      </ul>
      <div className="mt-2 text-[11px] text-ink-500">Hover any of them on the map for its numbers.</div>
    </details>
  );
}
