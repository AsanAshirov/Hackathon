import { useEffect, useRef, useState } from "react";
import type { MapRef } from "react-map-gl/maplibre";
import MapView, { BASEMAPS, MODE_LABELS, S2_YEARS, type Basemap, type LayerVis, type Mode, type Side, type Tool } from "./components/MapView";
import HotspotInspector, { useRankedHotspots, type RankedHotspot } from "./components/HotspotInspector";
import DistrictDrawer from "./components/DistrictDrawer";
import AreaPanel from "./components/AreaPanel";
import { PANELS, TABS, type Tab } from "./components/Panels";
import { Legend } from "./components/ui";
import { getHealth, loadBundle, type Bundle, type Health } from "./lib/data";
import { districtRing, type Selection } from "./lib/area";
import { fmt } from "./lib/colors";

const MODES: { id: Mode; label: string }[] = [
  { id: "none", label: "Map only" }, { id: "lst", label: "Surface temp." }, { id: "anomaly", label: "Anomaly" }, { id: "ndvi", label: "Vegetation" },
  { id: "persistence", label: "Persistence" }, { id: "priority", label: "Priority" },
];

const Icon = {
  rect: <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6"><rect x="2.5" y="3.5" width="11" height="9" rx="1" strokeDasharray="2.5 1.5" /></svg>,
  poly: <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6"><path d="M3 5l5-3 5 4-2 7-7-1z" strokeLinejoin="round" /><circle cx="3" cy="5" r="1.2" fill="currentColor" /><circle cx="8" cy="2" r="1.2" fill="currentColor" /><circle cx="13" cy="6" r="1.2" fill="currentColor" /></svg>,
  cube: <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5"><path d="M8 1.8 14 5v6l-6 3.2L2 11V5z M2 5l6 3.2L14 5 M8 8.2v6" strokeLinejoin="round" /></svg>,
};

export default function App() {
  const [b, setB] = useState<Bundle | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [tab, setTab] = useState<Tab>("overview");
  const [mode, setMode] = useState<Mode>("lst");
  const [date, setDate] = useState<string>("");
  const [swipe, setSwipe] = useState<Side | null>(null);
  const [inspect, setInspect] = useState<string | null>(null);
  const [vis, setVis] = useState<LayerVis>({ hotspots: true, districts: true, refs: true });
  const [opacity, setOpacity] = useState(0.9);
  const [basemap, setBasemap] = useState<Basemap>("light");
  const [is3D, set3D] = useState(false);
  const [lstRes, setLstRes] = useState<"cells" | "raster">("cells");
  const [tool, setTool] = useState<Tool>("none");
  const [selections, setSelections] = useState<Selection[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const mapRef = useRef<MapRef | null>(null);
  const ranked = useRankedHotspots(b);

  useEffect(() => {
    loadBundle().then((x) => { setB(x); setDate(x.meta.core_dates[0]); }).catch((e) => setErr(String(e)));
    getHealth().then(setHealth);
  }, []);
  useEffect(() => { if (tab === "priority") setMode("priority"); else if (mode === "priority") setMode("lst"); }, [tab]); // eslint-disable-line

  if (err) return <div className="grid h-full place-items-center p-8 text-sm text-rose-700">Could not load data: {err}</div>;
  if (!b) return <div className="grid h-full place-items-center text-sm text-ink-500">Loading Tashkent surface temperature…</div>;

  const fit = (ring: [number, number][], right = 440) => {
    const xs = ring.map((c) => c[0]), ys = ring.map((c) => c[1]);
    mapRef.current?.fitBounds([[Math.min(...xs), Math.min(...ys)], [Math.max(...xs), Math.max(...ys)]], { padding: { top: 140, bottom: 110, left: 340, right }, duration: 900, maxZoom: 14 });
  };
  const select = (d: string | null) => { setSelected(d); if (d) { const r = districtRing(b, d); if (r) fit(r, 400); } };
  const flyTo = (lon: number, lat: number) => mapRef.current?.flyTo({ center: [lon, lat], zoom: 13.2, duration: 900 });

  const addSelection = (ring: [number, number][], source: Selection["source"], name?: string) => {
    setSelections((cur) => {
      const id: "A" | "B" = cur.length === 0 ? "A" : cur.some((s) => s.id === "A") && cur.length === 1 ? (cur[0].id === "A" ? "B" : "A") : "B";
      const next = cur.filter((s) => s.id !== id).concat({ id, ring, source, name: name ?? `Area ${id}` });
      return next.sort((x, y) => x.id.localeCompare(y.id));
    });
    setTool("none"); setSelected(null);
  };
  const compareDistrict = (name: string) => { const r = districtRing(b, name); if (r) addSelection(r, "district", name); };

  const Panel = PANELS[tab];
  const dates = b.meta.scenes.map((s) => s.date);
  const first = dates[0], latest = b.meta.core_dates[b.meta.core_dates.length - 1];
  const modes = MODES.concat(b.meta.scenes.some((s) => s.rgb) ? [{ id: "rgb", label: "Landsat RGB" }] : []);
  const PRESETS: { label: string; left: Side; right: Side }[] = [
    { label: "Imagery ⇆ Heat", left: { basemap: "satellite", mode: "none", date }, right: { basemap: "satellite", mode: "lst", date } },
    { label: `Heat ${first.slice(0, 4)} ⇆ ${latest.slice(0, 4)}`, left: { basemap: "light", mode: "lst", date: first }, right: { basemap: "light", mode: "lst", date: latest } },
    { label: "Imagery 2018 ⇆ 2025", left: { basemap: "s2_2018", mode: "none", date }, right: { basemap: "s2_2025", mode: "none", date } },
    { label: "Heat ⇆ Vegetation", left: { basemap: "light", mode: "lst", date }, right: { basemap: "light", mode: "ndvi", date } },
    { label: "Imagery ⇆ Persistence", left: { basemap: "s2_auto", mode: "none", date }, right: { basemap: "s2_auto", mode: "persistence", date } },
  ];
  const applyPreset = (pr: (typeof PRESETS)[number]) => { setBasemap(pr.left.basemap); setMode(pr.left.mode); setDate(pr.left.date); setSwipe(pr.right); set3D(false); };
  const goHotspot = (h: RankedHotspot) => { setInspect(h.id); fit(h.ring, 460); };
  const MAP_KINDS: [string, string][] = [["light", "Light"], ["streets", "Streets"], ["dark", "Dark"], ["satellite", "Satellite (Esri)"], ["s2", "Sentinel-2"]];
  const mapPicker = (v: Basemap, set: (b: Basemap) => void, cls: string) => {
    const kind = v.startsWith("s2_") ? "s2" : v;
    return (
      <>
        <select aria-label="Map" value={kind} onChange={(e) => set(e.target.value === "s2" ? "s2_auto" : (e.target.value as Basemap))} className={cls}>
          {MAP_KINDS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select>
        {kind === "s2" && (
          <select aria-label="Sentinel-2 year" value={v} onChange={(e) => set(e.target.value as Basemap)} className={cls}>
            <option value="s2_auto">Year: auto (match date)</option>
            {S2_YEARS.map((y) => <option key={y} value={`s2_${y}`}>{y}</option>)}
          </select>
        )}
      </>
    );
  };
  const sideControls = (v: Side, set: (v: Side) => void) => (
    <div className="flex items-center gap-1">
      {mapPicker(v.basemap, (bm) => set({ ...v, basemap: bm }), "min-w-0 flex-1 rounded-md bg-white/10 px-1.5 py-1 text-[12px] text-white outline-none ring-1 ring-white/15 [&>option]:text-ink-900")}
      <select aria-label="Side layer" value={v.mode} onChange={(e) => set({ ...v, mode: e.target.value as Mode })} className="min-w-0 flex-1 rounded-md bg-white/10 px-1.5 py-1 text-[12px] text-white outline-none ring-1 ring-white/15 [&>option]:text-ink-900">
        {modes.map((m) => <option key={m.id} value={m.id}>{MODE_LABELS[m.id]}</option>)}
      </select>
      <select aria-label="Side date" value={v.date} onChange={(e) => set({ ...v, date: e.target.value })} className="min-w-0 flex-1 rounded-md bg-white/10 px-1.5 py-1 text-[12px] text-white outline-none ring-1 ring-white/15 [&>option]:text-ink-900">
        {dates.map((d) => <option key={d} value={d}>{fmt.date(d)}</option>)}
      </select>
    </div>
  );
  const btn = (on: boolean) => `inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[12px] font-medium ${on ? "bg-ink-900 text-white" : "text-ink-600 hover:bg-ink-100"}`;

  return (
    <div className="flex h-full bg-ink-50 text-ink-900">
      {/* sidebar */}
      <aside className="z-20 flex w-[392px] shrink-0 flex-col border-r border-ink-200 bg-ink-50">
        <header className="border-b border-ink-200 px-5 pb-3 pt-4">
          <div className="flex items-center gap-2">
            <div className="size-6 rounded-md" style={{ background: "conic-gradient(from 200deg, #fae892, #dd744f, #7f3b34, #fae892)" }} />
            <h1 className="text-[15px] font-semibold tracking-tight">Tashkent Heat Atlas</h1>
            {b.meta.synthetic && <span className="ml-auto rounded-full bg-amber-100 px-2 py-0.5 text-[10.5px] font-semibold text-amber-900 ring-1 ring-amber-300" title="Placeholder data until the analysis pipeline delivers">SYNTHETIC DATA</span>}
          </div>
          <p className="mt-1 text-[12px] text-ink-500">Land surface temperature from Landsat 8/9 — where the city's surfaces overheat, and why.</p>
          <nav className="mt-3 flex flex-wrap gap-1">
            {TABS.map((t) => <button key={t.id} onClick={() => setTab(t.id)} className={btn(tab === t.id)}>{t.label}</button>)}
          </nav>
        </header>
        <div className="flex-1 overflow-y-auto px-5 py-4">
          <Panel b={b} date={date} selected={selected} onSelect={select} onFlyTo={flyTo} />
        </div>
        <footer className="flex items-center gap-2 border-t border-ink-200 px-5 py-2 text-[10.5px] text-ink-500">
          <span className={`size-1.5 rounded-full ${b.backend ? "bg-emerald-500" : "bg-amber-500"}`} />
          {b.backend ? "API connected" : "Static mode (API offline)"} · model: {health?.model.name ?? health?.model.kind ?? "precomputed"}
        </footer>
      </aside>

      {/* map */}
      <main className="relative flex-1">
        <MapView b={b} mode={mode} date={date} swipe={swipe} vis={vis} opacity={opacity} basemap={basemap} is3D={is3D}
                 lstRes={lstRes} inspect={inspect} onInspect={(id) => { const h = ranked.find((r) => r.id === id); if (h) goHotspot(h); }}
                 selected={selected} onSelect={(d) => { setSelected(d); }} mapRef={mapRef}
                 tool={tool} selections={selections} onDrawn={(ring, kind) => { addSelection(ring, kind); }} onCancelDraw={() => setTool("none")} />

        {/* top-left toolbars */}
        <div className="pointer-events-none absolute left-3 top-3 z-10 flex flex-col items-start gap-2">
          <div className="pointer-events-auto flex rounded-lg bg-white/95 p-1 shadow-md ring-1 ring-black/5">
            {modes.map((m) => <button key={m.id} onClick={() => setMode(m.id)} className={btn(mode === m.id)}>{m.label}</button>)}
            <div className="mx-1 w-px bg-ink-200" />
            {(mode === "lst" || swipe?.mode === "lst") && !is3D && (
              <div className="ml-1 flex items-center rounded-md bg-ink-100 p-0.5 text-[11px]" title="Surface temperature as 300 m cells or the full 30 m raster">
                {(["cells", "raster"] as const).map((r) => (
                  <button key={r} onClick={() => setLstRes(r)} className={`rounded px-2 py-0.5 font-medium ${lstRes === r ? "bg-white text-ink-900 shadow-sm" : "text-ink-500"}`}>{r === "cells" ? "300 m cells" : "30 m"}</button>
                ))}
              </div>
            )}
            <div className="mx-1 w-px bg-ink-200" />
            <button onClick={() => set3D(!is3D)} className={btn(is3D)} title="Extrude 300 m cells by surface temperature">{Icon.cube}3D</button>
          </div>
          <div className="pointer-events-auto flex flex-wrap items-center gap-3 rounded-lg bg-white/95 px-3 py-1.5 text-[12px] shadow-md ring-1 ring-black/5">
            {([["hotspots", "Hotspot zones"], ["districts", "Districts"], ["refs", "Reference zones"]] as const).map(([k, l]) => (
              <label key={k} className="flex cursor-pointer items-center gap-1.5 text-ink-700">
                <input type="checkbox" checked={vis[k]} onChange={(e) => setVis({ ...vis, [k]: e.target.checked })} className="accent-ink-900" />{l}
              </label>
            ))}
            <label className="flex items-center gap-1.5 text-ink-500">Map
              {mapPicker(basemap, setBasemap, "rounded-md bg-ink-100 px-1.5 py-0.5 font-medium text-ink-800 outline-none")}
            </label>
            <label className="flex items-center gap-1.5 text-ink-500">Opacity
              <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} className="w-16 accent-ink-900" />
            </label>
          </div>
          <div className="pointer-events-auto flex items-center gap-1 rounded-lg bg-white/95 p-1 shadow-md ring-1 ring-black/5">
            <span className="px-1.5 text-[11px] font-medium uppercase tracking-wide text-ink-500">Select</span>
            <button onClick={() => setTool(tool === "rect" ? "none" : "rect")} className={btn(tool === "rect")}>{Icon.rect}Rectangle</button>
            <button onClick={() => setTool(tool === "poly" ? "none" : "poly")} className={btn(tool === "poly")}>{Icon.poly}Polygon</button>
            {selections.length > 0 && <button onClick={() => setSelections([])} className={btn(false)}>Clear ({selections.length})</button>}
          </div>
        </div>

        {/* bottom: date bar */}
        <div className="pointer-events-none absolute inset-x-0 bottom-4 z-10 flex justify-center">
          <div className="pointer-events-auto flex max-w-[calc(100%-24px)] items-center gap-1 overflow-x-auto rounded-xl bg-white/95 p-1.5 shadow-lg ring-1 ring-black/5">
            {[...new Set(b.meta.scenes.map((s) => s.date.slice(0, 4)))].map((year, i) => (
              <div key={year} className={`shrink-0 ${i ? "border-l border-ink-200 pl-1" : ""}`}>
                <div className="px-1.5 text-[9.5px] font-semibold leading-none tracking-wide text-ink-400">{year}</div>
                <div className="mt-0.5 flex gap-0.5">
                  {b.meta.scenes.filter((s) => s.date.startsWith(year)).map((s) => (
                    <button key={s.date} onClick={() => setDate(s.date)}
                            title={`${fmt.date(s.date)} · ${s.role === "holdout" ? "hold-out scene, not used to build the hotspot map" : s.role === "core" ? "core summer 2026 scene" : "multi-year scene"} · city median ${s.city_median_c.toFixed(1)} °C`}
                            className={`shrink-0 rounded-lg px-1.5 py-1 text-left ${date === s.date ? "bg-ink-900 text-white" : "hover:bg-ink-100"}`}>
                      <div className="whitespace-nowrap text-[12px] font-medium tabular-nums">{fmt.dateShort(s.date)}</div>
                      <div className={`whitespace-nowrap text-[10px] tabular-nums ${date === s.date ? "text-white/60" : s.role === "holdout" ? "text-violet-700" : "text-ink-500"}`}>{s.city_median_c.toFixed(1)}°{s.role === "holdout" ? " · hold-out" : ""}</div>
                    </button>
                  ))}
                </div>
              </div>
            ))}
            {(mode === "ndvi" || mode === "persistence" || mode === "priority") && !swipe && (
              <div className="ml-1 w-36 shrink-0 text-[10.5px] leading-tight text-ink-500">{MODE_LABELS[mode]} combines all dates — the date changes the 3D height and the Sentinel-2 year (auto)</div>
            )}
            <div className="mx-1 h-8 w-px shrink-0 bg-ink-200" />
            <button onClick={() => (swipe ? setSwipe(null) : applyPreset(PRESETS[0]))}
                    className={`shrink-0 whitespace-nowrap rounded-lg px-3 py-2 text-[12px] font-semibold ${swipe ? "bg-cyan-500 text-ink-900" : "bg-ink-100 text-ink-800 hover:bg-ink-200"}`}>⇆ Swipe{swipe ? " on" : ""}</button>
            <button onClick={() => ranked[0] && goHotspot(ranked[0])} className="shrink-0 whitespace-nowrap rounded-lg bg-amber-400 px-3 py-2 text-[12px] font-semibold text-amber-950 hover:bg-amber-300">Inspect hotspots</button>
          </div>
        </div>

        {swipe && (
          <div className="pointer-events-auto absolute left-3 top-[148px] z-20 w-[440px] rounded-xl bg-ink-900/92 p-2.5 text-white shadow-2xl ring-1 ring-white/10 backdrop-blur">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[10.5px] font-semibold uppercase tracking-[0.14em] text-cyan-300">Swipe compare</span>
              <div className="flex gap-1">
                <button onClick={() => { const l = { basemap, mode, date }; setBasemap(swipe.basemap); setMode(swipe.mode); setDate(swipe.date); setSwipe(l); }} className="rounded-md px-2 py-0.5 text-[11px] text-cyan-300 hover:bg-white/10">⇆ swap sides</button>
                <button onClick={() => setSwipe(null)} className="rounded-md px-1.5 py-0.5 text-white/60 hover:bg-white/10" aria-label="Close swipe">✕</button>
              </div>
            </div>
            <div className="grid grid-cols-[40px_1fr] items-center gap-y-1.5">
              <span className="text-[11px] text-white/50">Left</span>{sideControls({ basemap, mode, date }, (v) => { setBasemap(v.basemap); setMode(v.mode); setDate(v.date); })}
              <span className="text-[11px] text-white/50">Right</span>{sideControls(swipe, setSwipe)}
            </div>
            <div className="mt-2 flex flex-wrap gap-1.5 border-t border-white/10 pt-2">
              {PRESETS.map((pr) => <button key={pr.label} onClick={() => applyPreset(pr)} className="rounded-full bg-white/10 px-2.5 py-0.5 text-[11px] text-white/85 hover:bg-cyan-400 hover:text-ink-900">{pr.label}</button>)}
            </div>
          </div>
        )}

        <div className="absolute bottom-24 left-3 z-10"><Legend meta={b.meta} date={date} mode={mode} /></div>

        {/* right panel: district profile wins, otherwise area comparison */}
        {(inspect || selected || selections.length > 0) && (
          <div className="pointer-events-none absolute bottom-24 right-3 top-3 z-20 flex">
            {inspect
              ? <HotspotInspector b={b} rows={ranked} id={inspect} onGo={goHotspot} onClose={() => setInspect(null)}
                                  onCompare={(h) => { addSelection([...h.ring], "poly", h.id.toUpperCase()); setInspect(null); }} />
              : selected
              ? <DistrictDrawer b={b} name={selected} onClose={() => setSelected(null)} onCompare={() => compareDistrict(selected)} />
              : <AreaPanel b={b} selections={selections} onRemove={(id) => setSelections((c) => c.filter((s) => s.id !== id))} onClear={() => setSelections([])}
                           onRename={(id, name) => setSelections((c) => c.map((s) => (s.id === id ? { ...s, name } : s)))} />}
          </div>
        )}
      </main>
    </div>
  );
}
