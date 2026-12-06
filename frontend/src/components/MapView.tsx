import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import MapGL, { Layer, Source, NavigationControl, ScaleControl, type MapRef, type ViewState, type MapLayerMouseEvent } from "react-map-gl/maplibre";
import type { StyleSpecification } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import type { Bundle, CellProps } from "../lib/data";
import { rasterUrl } from "../lib/data";
import { NDVI_SEQ, PERSIST_SEQ, PRIORITY_SEQ, TEMP_DIV, TEMP_SEQ, fmt, rampColor, rampExpression } from "../lib/colors";
import { SEL_COLORS, type Selection } from "../lib/area";
import { useActivePlan, type PlanHover } from "../lib/planner";
import { useWebView, webLayerFor } from "../lib/webLayers";
import { PARK_COLORS, REFUGE_COLOR, parkName, parkStatus, useActiveParks, type ParkProps } from "../lib/parks";
import { kindName, useActiveSites } from "../lib/sites";

export type Mode = "none" | "rgb" | "lst" | "anomaly" | "ndvi" | "persistence" | "priority" | "night" | "street";
export type Side = { basemap: Basemap; mode: Mode; date: string };
export type LayerVis = { hotspots: boolean; districts: boolean; refs: boolean };
export type Tool = "none" | "rect" | "poly";
export type Basemap = "light" | "streets" | "dark" | "satellite" | "s2_auto" | `s2_${number}`;
/** EOX Sentinel-2 cloudless annual mosaics that exist (2017 is empty over Tashkent; 2026 not yet published). */
export const S2_YEARS = [2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018, 2016];
/** "s2_auto" follows the selected date: newest mosaic not later than the date's year. */
export function resolveBasemap(b: Basemap, date: string): Exclude<Basemap, "s2_auto"> {
  if (b !== "s2_auto") return b;
  const y = Number(date.slice(0, 4));
  return `s2_${S2_YEARS.find((x) => x <= y) ?? S2_YEARS[S2_YEARS.length - 1]}`;
}

/** 3D columns: metres of height per degree a 300 m cell is hotter than the city median on the date shown. */
export const COLUMN_M_PER_C = 120;

// ------------------------------------------------------------------ basemaps
const GLYPHS = "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf";

/**
 * Place and street names in Uzbek Latin. In Uzbekistan OpenStreetMap's own name is mostly Uzbek Latin already
 * ("Toshkent", "Chilonzor", "Chambil ko'chasi"); the stock styles replaced it by the English name or stacked Latin
 * and Cyrillic. Rule: the name as mapped, unless it is in another script (Cyrillic across the Kazakh border, Russian
 * street names), then its Latin form when there is one. ("name:nonlatin" holds the non-Latin part; the Uzbek ʻ alone
 * also lands there, hence the length test.)
 */
const UZ_NAME = ["case", [">", ["length", ["coalesce", ["get", "name:nonlatin"], ""]], 2], ["coalesce", ["get", "name:latin"], ["get", "name"]], ["get", "name"]];
function uzLabels(st: StyleSpecification): StyleSpecification {
  return { ...st, layers: st.layers.map((l) => l.type === "symbol" && /"name/.test(JSON.stringify(l.layout?.["text-field"] ?? ""))
    ? { ...l, layout: { ...l.layout, "text-field": UZ_NAME as never } } : l) };
}

/** Offline copy of the vector base maps (pipeline/fetch_basemap.py, served at /basemap); null = use the online maps. */
let localBasemap: string | null = null;
const vectorStyles: Record<string, StyleSpecification> = {};
const VECTOR_ONLINE: Record<string, string> = {
  light: "https://tiles.openfreemap.org/styles/positron", streets: "https://tiles.openfreemap.org/styles/liberty", dark: "https://tiles.openfreemap.org/styles/dark",
};
/** Run once before the first render: loads the three vector styles (local copy first) with Uzbek labels. */
export async function initBasemaps(): Promise<void> {
  const origin = location.origin;
  try {
    const r = await fetch("/basemap/index.json", { signal: AbortSignal.timeout(3000) });
    if (r.ok) { await r.json(); localBasemap = `${origin}/basemap`; }
  } catch { /* no offline copy, or the page is served without the backend */ }
  await Promise.all(Object.entries(VECTOR_ONLINE).map(async ([k, online]) => {
    try {
      const r = await fetch(localBasemap ? `/basemap/styles/${k}.json` : online, { signal: AbortSignal.timeout(5000) });
      vectorStyles[k] = uzLabels(JSON.parse((await r.text()).replaceAll("{origin}", origin)));
    } catch { /* keep the URL: MapLibre retries, and the map falls back to a plain background if that fails too */ }
  }));
}

/** Satellite photo with vector place and street names on top (Uzbek Latin, from the base-map tiles). */
function imageryStyle(tiles: string[], attribution: string, muted: boolean): StyleSpecification {
  const light = muted;  // a muted photo is light grey: dark names with a light halo, as on the Light map
  const paint = { "text-color": light ? "#27272a" : "#fff", "text-halo-color": light ? "rgba(255,255,255,.9)" : "rgba(0,0,0,.8)", "text-halo-width": 1.4 };
  const place = (id: string, classes: string[], minzoom: number, size: number, font: string) => ({
    id, type: "symbol" as const, source: "omt", "source-layer": "place", minzoom,
    filter: ["in", ["get", "class"], ["literal", classes]] as never,
    layout: { "text-field": UZ_NAME as never, "text-font": [font], "text-size": size, "text-max-width": 8 }, paint,
  });
  return {
    version: 8, glyphs: localBasemap ? `${localBasemap}/fonts/{fontstack}/{range}.pbf` : GLYPHS,
    sources: {
      base: { type: "raster", tiles, tileSize: 256, attribution, maxzoom: 18 },
      omt: localBasemap
        ? { type: "vector", tiles: [`${localBasemap}/tiles/{z}/{x}/{y}.pbf`], maxzoom: 14, attribution: "© OpenMapTiles © OpenStreetMap contributors" }
        : { type: "vector", url: "https://tiles.openfreemap.org/planet" },
    },
    layers: [
      { id: "base", type: "raster", source: "base",
        paint: muted ? { "raster-saturation": -0.85, "raster-contrast": -0.3, "raster-brightness-min": 0.42, "raster-brightness-max": 1 } : {} },
      { id: "lbl-road", type: "symbol", source: "omt", "source-layer": "transportation_name", minzoom: 14,
        layout: { "symbol-placement": "line", "text-field": UZ_NAME as never, "text-font": ["Noto Sans Regular"], "text-size": 11 }, paint },
      place("lbl-place-small", ["suburb", "quarter", "neighbourhood", "village", "hamlet"], 11, 12, "Noto Sans Regular"),
      place("lbl-place-town", ["town"], 8, 13, "Noto Sans Bold"),
      place("lbl-place-city", ["city"], 4, 16, "Noto Sans Bold"),
    ],
  };
}

type BasemapDef = { label: string; dark: boolean; online?: string; imagery?: { tiles: string[]; attribution: string } };
export const BASEMAPS: Record<string, BasemapDef> = {
  light: { label: "Light", online: VECTOR_ONLINE.light, dark: false },
  streets: { label: "Streets", online: VECTOR_ONLINE.streets, dark: false },
  dark: { label: "Dark", online: VECTOR_ONLINE.dark, dark: true },
  satellite: { label: "Satellite", dark: true, imagery: { tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"], attribution: "Imagery © Esri, Maxar, Earthstar Geographics" } },
  ...Object.fromEntries(S2_YEARS.map((y) => [`s2_${y}`, {
    label: `Sentinel-2 ${y}`, dark: true,
    imagery: { tiles: [`https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless${y === 2016 ? "" : `-${y}`}_3857/default/g/{z}/{y}/{x}.jpg`],
               attribution: `Sentinel-2 cloudless ${y} by EOX IT Services GmbH (contains modified Copernicus Sentinel data ${y})` },
  }])),
};
const styleCache = new Map<string, StyleSpecification>();
function styleOf(key: string, muted: boolean): string | StyleSpecification {
  const bm = BASEMAPS[key];
  if (!bm.imagery) return vectorStyles[key] ?? bm.online!;
  const k = `${key}|${muted}|${localBasemap}`;
  if (!styleCache.has(k)) styleCache.set(k, imageryStyle(bm.imagery.tiles, bm.imagery.attribution, muted));
  return styleCache.get(k)!;
}

/** Satellite photos greyed and lightened so the heat colours read as on the Light map (toggle in the Map picker). */
let imageryMuted = false;
const mutedSubs = new Set<() => void>();
export function setImageryMuted(v: boolean) { imageryMuted = v; mutedSubs.forEach((f) => f()); }
export function useImageryMuted(): boolean {
  return useSyncExternalStore((f) => { mutedSubs.add(f); return () => mutedSubs.delete(f); }, () => imageryMuted);
}
export const MODE_LABELS: Record<Mode, string> = { none: "Map only", rgb: "Landsat true colour", lst: "Surface temp.", anomaly: "Anomaly", ndvi: "Vegetation", persistence: "Persistence", priority: "Priority", night: "Night (MODIS)", street: "Street level 10 m" };
const OFFLINE_STYLE: StyleSpecification = { version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": "#efeee9" } }] };

/** What is under the pointer: a facility dot beats a planned cell beats a grid cell. */
type SiteHover = { name: string; kind: string; district: string; a: number; canopy: number; hot: number };
type StreetHover = { street?: string; highway: string; anomaly_c: number; heat_class: string; shade_pct: number; canopy_pct: number; priority?: number };
type HoverIn = { x: number; y: number } & ({ cell: CellProps } | { plan: PlanHover } | { site: SiteHover } | { street: StreetHover } | { park: ParkProps });
type Hover = (HoverIn & { date: string; median?: number }) | null;
type Draft = { kind: "rect" | "poly"; pts: [number, number][]; cursor: [number, number] | null } | null;

type Props = {
  b: Bundle; mode: Mode; date: string; basemap: Basemap; swipe: Side | null; vis: LayerVis; opacity: number; is3D: boolean;
  inspect: string | null; onInspect: (id: string) => void; lstRes: "cells" | "raster";
  selected: string | null; onSelect: (district: string | null) => void; mapRef: React.RefObject<MapRef | null>;
  tool: Tool; selections: Selection[]; onDrawn: (ring: [number, number][], kind: "rect" | "poly") => void; onCancelDraw: () => void;
};

function centroid(geom: GeoJSON.Polygon | GeoJSON.MultiPolygon): [number, number] {
  const ring = geom.type === "Polygon" ? geom.coordinates[0] : geom.coordinates.reduce((a, p) => (p[0].length > a.length ? p[0] : a), [] as number[][]);
  const [sx, sy] = ring.reduce(([x, y], [a, b]) => [x + a, y + b], [0, 0]);
  return [sx / ring.length, sy / ring.length];
}

export default function MapView(p: Props) {
  const { b } = p;
  const [bx0, by0, bx1, by1] = b.meta.bounds;
  const [view, setView] = useState<ViewState>({ longitude: (bx0 + bx1) / 2, latitude: (by0 + by1) / 2, zoom: 10.6, bearing: 0, pitch: 0, padding: { top: 0, bottom: 0, left: 0, right: 0 } });
  const [split, setSplit] = useState(0.5);
  const [hover, setHover] = useState<Hover>(null);
  const [draft, setDraft] = useState<Draft>(null);
  const wrap = useRef<HTMLDivElement>(null);

  useEffect(() => { setDraft(null); }, [p.tool]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") { setDraft(null); p.onCancelDraw(); } if (e.key === "Enter" && draft?.kind === "poly" && draft.pts.length >= 3) finish(draft.pts, "poly"); };
    window.addEventListener("keydown", onKey); return () => window.removeEventListener("keydown", onKey);
  });
  useEffect(() => { p.mapRef.current?.easeTo({ pitch: p.is3D ? 55 : 0, bearing: p.is3D ? -18 : 0, duration: 800 }); }, [p.is3D]); // eslint-disable-line

  const finish = (pts: [number, number][], kind: "rect" | "poly") => { setDraft(null); p.onDrawn([...pts, pts[0]], kind); };

  const labels = useMemo(() => ({
    type: "FeatureCollection" as const,
    features: b.districts.features.map((f) => ({ type: "Feature" as const, properties: { name: f.properties.name }, geometry: { type: "Point" as const, coordinates: centroid(f.geometry) } })),
  }), [b]);

  const selGeo = useMemo(() => ({
    type: "FeatureCollection" as const,
    features: p.selections.flatMap((s) => {
      const xs = s.ring.map((c) => c[0]), ys = s.ring.map((c) => c[1]);
      return [
        { type: "Feature" as const, properties: { id: s.id, color: SEL_COLORS[s.id] }, geometry: { type: "Polygon" as const, coordinates: [s.ring] } },
        { type: "Feature" as const, properties: { id: s.id, color: SEL_COLORS[s.id], label: true }, geometry: { type: "Point" as const, coordinates: [Math.min(...xs), Math.max(...ys)] } },
      ];
    }),
  }), [p.selections]);

  const draftGeo = useMemo(() => {
    if (!draft) return null;
    let ring: [number, number][] = [];
    if (draft.kind === "rect" && draft.cursor && draft.pts[0]) {
      const [[x0, y0], [x1, y1]] = [draft.pts[0], draft.cursor];
      ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]];
    } else if (draft.kind === "poly") ring = [...draft.pts, ...(draft.cursor ? [draft.cursor] : [])];
    if (ring.length < 2) return null;
    return { type: "FeatureCollection" as const, features: [
      { type: "Feature" as const, properties: {}, geometry: { type: "LineString" as const, coordinates: draft.kind === "poly" ? [...ring, ring[0]] : ring } },
      ...draft.pts.map((c) => ({ type: "Feature" as const, properties: {}, geometry: { type: "Point" as const, coordinates: c } })),
    ] };
  }, [draft]);

  const draw = {
    down: (e: MapLayerMouseEvent) => { if (p.tool === "rect") setDraft({ kind: "rect", pts: [[e.lngLat.lng, e.lngLat.lat]], cursor: null }); },
    move: (e: MapLayerMouseEvent) => { if (draft) setDraft({ ...draft, cursor: [e.lngLat.lng, e.lngLat.lat] }); },
    up: (e: MapLayerMouseEvent) => {
      if (p.tool !== "rect" || !draft?.pts[0]) return;
      const [x0, y0] = draft.pts[0], x1 = e.lngLat.lng, y1 = e.lngLat.lat;
      if (Math.abs(x1 - x0) < 1e-4 || Math.abs(y1 - y0) < 1e-4) { setDraft(null); return; }
      finish([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "rect");
    },
    click: (e: MapLayerMouseEvent) => {
      if (p.tool !== "poly") return false;
      const pt: [number, number] = [e.lngLat.lng, e.lngLat.lat];
      const pts = draft?.pts ?? [];
      if (pts.length >= 3) {
        const first = p.mapRef.current?.project(pts[0]);
        if (first && Math.hypot(first.x - e.point.x, first.y - e.point.y) < 12) { finish(pts, "poly"); return true; }
      }
      setDraft({ kind: "poly", pts: [...pts, pt], cursor: pt });
      return true;
    },
    dbl: (e: MapLayerMouseEvent) => { if (p.tool === "poly" && draft && draft.pts.length >= 3) { e.preventDefault(); finish(draft.pts, "poly"); } },
  };

  const startDrag = (e: React.PointerEvent) => {
    e.preventDefault();
    const move = (ev: PointerEvent) => { const r = wrap.current!.getBoundingClientRect(); setSplit(Math.min(0.95, Math.max(0.05, (ev.clientX - r.left) / r.width))); };
    const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
  };

  const left: Side = { basemap: p.basemap, mode: p.mode, date: p.date };
  const panes = p.swipe ? [left, p.swipe] : [left];
  const sideLabel = (x: Side) => `${BASEMAPS[resolveBasemap(x.basemap, x.date)].label}${x.basemap === "s2_auto" ? " (auto)" : ""}${x.mode === "none" ? "" : ` · ${MODE_LABELS[x.mode]}${x.mode === "ndvi" || x.mode === "priority" || x.mode === "persistence" ? "" : ` · ${fmt.date(x.date)}`}`}`;
  return (
    <div ref={wrap} className="absolute inset-0 overflow-hidden" onMouseLeave={() => setHover(null)}>
      {panes.map((side, i) => (
        <div key={i} className="absolute inset-0" style={i === 1 ? { clipPath: `inset(0 0 0 ${split * 100}%)` } : undefined}>
          <Pane {...p} {...side} view={view} setView={setView} labels={labels} primary={i === 0} selGeo={selGeo} draftGeo={draftGeo} draw={draw}
                onHover={(h) => setHover(h && p.tool === "none" ? { ...h, date: side.date, median: b.meta.scenes.find((s) => s.date === side.date)?.city_median_c } as Hover : null)} />
        </div>
      ))}
      {p.swipe && (
        <>
          <div className="absolute top-0 bottom-0 z-10 w-px bg-white/90 shadow-[0_0_0_1px_rgba(0,0,0,.15)]" style={{ left: `${split * 100}%` }}>
            <button onPointerDown={startDrag} aria-label="Drag to compare"
              className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 size-9 rounded-full bg-white shadow-lg ring-1 ring-black/10 cursor-ew-resize grid place-items-center text-ink-600">
              <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6"><path d="M6 3 2 8l4 5M10 3l4 5-4 5" /></svg>
            </button>
          </div>
          <DateTag style={{ left: `calc(${split * 100}% - 12px)`, transform: "translateX(-100%)" }} text={sideLabel(left)} label="Left" />
          <DateTag style={{ left: `calc(${split * 100}% + 12px)` }} text={sideLabel(p.swipe)} label="Right" />
        </>
      )}
      {p.tool !== "none" && (
        <div className="pointer-events-none absolute left-1/2 top-[132px] z-20 -translate-x-1/2 rounded-full bg-ink-900/90 px-3.5 py-1.5 text-[12px] text-white shadow-lg">
          {p.tool === "rect" ? "Drag on the map to draw a rectangle" : draft?.pts.length ? `Click to add points · double-click, Enter or click the first point to finish (${draft.pts.length})` : "Click to start a polygon"} · Esc to cancel
        </div>
      )}
      {hover && <Tooltip h={hover} />}
    </div>
  );
}

function DateTag({ text, style, label }: { text: string; style: React.CSSProperties; label: string }) {
  return <div style={style} className="absolute top-1/2 z-10 mt-8 whitespace-nowrap rounded-md bg-ink-900/90 px-2.5 py-1 text-xs text-white shadow ring-1 ring-black/5 tabular-nums"><span className="text-white/60">{label} · </span><span className="font-medium">{text}</span></div>;
}

const tipCls = "pointer-events-none absolute z-20 w-60 rounded-lg bg-ink-900/95 p-3 text-xs text-white shadow-xl backdrop-blur";
const Row = ({ k, v }: { k: string; v: string }) => <><span className="text-white/60">{k}</span><span className="text-right font-mono">{v}</span></>;

function Tooltip({ h }: { h: NonNullable<Hover> }) {
  if ("park" in h) {
    const q = h.park, st = parkStatus(q);
    return (
      <div className={tipCls} style={{ left: h.x + 14, top: h.y + 14 }}>
        <div className="text-[11px] uppercase tracking-wide text-white/60">{q.kind === "woodland" ? "Wood or tree belt" : q.kind === "cemetery" ? "Cemetery" : "Park or garden"} · {q.district}</div>
        <div className="mt-1 text-[13px] font-semibold leading-snug">{parkName(q)}</div>
        <div className="mt-1 text-[12px]" style={{ color: st === "cools" ? "#86efac" : st === "warm" ? "#c4b5fd" : "#d4d4d8" }}>
          {st === "cools" ? `Cools the streets around it by ${(q.cooling_c ?? 0).toFixed(1)} °C, reaching ~${Math.round(q.reach_m ?? 0)} m` : st === "warm" ? "Not cooler than the streets around it" : "Too narrow for the satellite to measure"}
        </div>
        <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 tabular-nums">
          <Row k="Area" v={`${q.area_ha} ha`} />
          <Row k="Tree canopy" v={`${Math.round(q.canopy * 100)}%`} />
          <Row k="Shade at 13:00" v={`${Math.round(q.shade13 * 100)}%`} />
          <Row k="Residents within 300 m" v={fmt.int(Math.round(q.residents_300m / 100) * 100)} />
        </div>
        <div className="mt-2 text-[11px] leading-snug text-white/70">{q.action.charAt(0).toUpperCase() + q.action.slice(1)}.</div>
      </div>
    );
  }
  if ("street" in h) {
    const s = h.street;
    return (
      <div className={tipCls} style={{ left: h.x + 14, top: h.y + 14 }}>
        <div className="text-[11px] uppercase tracking-wide text-white/60">Street piece · {s.highway}</div>
        <div className="mt-1 text-[13px] font-semibold leading-snug">{s.street || "Unnamed street"}</div>
        <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 tabular-nums">
          <Row k="vs city (modelled)" v={`${fmt.dc(s.anomaly_c)} · ${s.heat_class}`} />
          <Row k="In shade" v={`${Math.round(s.shade_pct)}%`} />
          <Row k="Tree canopy" v={`${Math.round(s.canopy_pct)}%`} />
          {s.priority != null && <Row k="Shade-first priority" v={`${Math.round(s.priority)}/100`} />}
        </div>
        <div className="mt-2 text-[10.5px] leading-snug text-white/50">Modelled 10 m surface heat within ~15 m of the street, tied to Landsat at 90 m; not a measurement.</div>
      </div>
    );
  }
  if ("site" in h) {
    const s = h.site;
    return (
      <div className={tipCls} style={{ left: h.x + 14, top: h.y + 14 }}>
        <div className="flex items-baseline justify-between gap-2"><span className="text-[11px] uppercase tracking-wide text-white/60">{kindName(s.kind)}</span><span className="truncate text-[10px] text-white/40">{s.district}</span></div>
        <div className="mt-1 text-[13px] font-semibold leading-snug">{s.name || `Unnamed ${kindName(s.kind)}`}</div>
        <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 tabular-nums">
          <Row k="Surroundings vs city" v={fmt.dc(s.a)} />
          <Row k="Hot on dates" v={fmt.pct(s.hot)} />
          <Row k="Tree canopy" v={fmt.pct(s.canopy)} />
        </div>
        <div className="mt-2 text-[10.5px] leading-snug text-white/50">Surface temperature of the 100 m around the site at ~11:04, summer mean. Not indoor or air temperature.</div>
      </div>
    );
  }
  if ("plan" in h) {
    const c = h.plan;
    return (
      <div className={tipCls} style={{ left: h.x + 14, top: h.y + 14 }}>
        <div className="flex items-baseline justify-between"><span className="text-[11px] uppercase tracking-wide text-white/60">Planned {c.res} m cell · #{c.order}</span><span className="text-[10px] text-white/40">{c.district}</span></div>
        <div className="mt-1 font-mono text-2xl tabular-nums">{fmt.int(c.trees)} <span className="text-[13px] text-white/60">trees</span></div>
        <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 tabular-nums">
          <Row k="Surface cooling" v={fmt.dc(-c.coolingC)} />
          <Row k="Residents" v={fmt.int(c.population)} />
          <Row k="Nearest canal, ariq" v={c.water_m == null ? "no data" : c.water_m === 0 ? "crosses it" : `${fmt.int(c.water_m)} m`} />
        </div>
        {c.sites && <div className="mt-2 text-[11px] text-white/80">Inside: {c.sites}</div>}
        <div className="mt-2 text-[10.5px] leading-snug text-white/50">Modelled change of late-morning surface temperature. Green patches inside show open ground where trees could go.</div>
      </div>
    );
  }
  const c = h.cell;
  return (
    <div className="pointer-events-none absolute z-20 w-60 rounded-lg bg-ink-900/95 p-3 text-xs text-white shadow-xl backdrop-blur" style={{ left: h.x + 14, top: h.y + 14 }}>
      <div className="flex items-baseline justify-between"><span className="text-[11px] uppercase tracking-wide text-white/60">{c.district}</span><span className="font-mono text-[10px] text-white/40">{c.id}</span></div>
      <div className="mt-1 font-mono text-2xl tabular-nums">{fmt.c(c.lst[h.date])}</div>
      <div className="text-[11px] text-white/60">LST · 300 m cell mean · {fmt.date(h.date)}</div>
      <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 tabular-nums">
        <span className="text-white/60">vs city, this date</span><span className="text-right font-mono">{h.median != null ? fmt.dc(c.lst[h.date] - h.median) : fmt.dc(c.anomaly_urban)}</span>
        <span className="text-white/60">vs green ref.</span><span className="text-right font-mono">{fmt.dc(c.anomaly_green)}</span>
        <span className="text-white/60">Hot on dates</span><span className="text-right font-mono">{fmt.pct(c.hot_freq)}</span>
        <span className="text-white/60">NDVI · tree canopy</span><span className="text-right font-mono">{c.ndvi.toFixed(2)} · {fmt.pct(c.canopy)}</span>
        <span className="text-white/60">Priority</span><span className="text-right font-mono">{c.priority.toFixed(0)}/100</span>
        {c.night_anomaly != null && <><span className="text-white/60">Night ~03:00 (1 km)</span><span className="text-right font-mono">{fmt.dc(c.night_anomaly)}</span></>}
      </div>
    </div>
  );
}

type DrawHandlers = { down: (e: MapLayerMouseEvent) => void; move: (e: MapLayerMouseEvent) => void; up: (e: MapLayerMouseEvent) => void; click: (e: MapLayerMouseEvent) => boolean; dbl: (e: MapLayerMouseEvent) => void };
type PaneProps = Props & {
  view: ViewState; setView: (v: ViewState) => void; primary: boolean; labels: GeoJSON.FeatureCollection;
  selGeo: GeoJSON.FeatureCollection; draftGeo: GeoJSON.FeatureCollection | null; draw: DrawHandlers;
  onHover: (h: HoverIn | null) => void;
  muted?: boolean;
};

/** 0 = today, 1 = after planting; eases between them in 0.9 s (instantly with reduced motion). */
function usePlanT(after: boolean): number {
  const [t, setT] = useState(after ? 1 : 0);
  const cur = useRef(t);
  useEffect(() => {
    const to = after ? 1 : 0, from = cur.current;
    if (from === to) return;
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) { cur.current = to; setT(to); return; }
    const start = performance.now();
    let raf = 0;
    const step = (now: number) => {
      const x = Math.min(1, (now - start) / 900), e = x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2;
      cur.current = from + (to - from) * e; setT(cur.current);
      if (x < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [after]);
  return t;
}

/** The 30 m open-ground image cut to the planned cells (drawn on a canvas, so no geometry work on the map). */
const mercX = (lon: number) => (lon * Math.PI) / 180;
const mercY = (lat: number) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
let plantableImg: Promise<HTMLImageElement | null> | null = null;
function usePlantableInPlan(b: Bundle, plan: ReturnType<typeof useActivePlan>): string | null {
  const [url, setUrl] = useState<string | null>(null);
  const src = b.meta.overlays?.plantable;
  useEffect(() => {
    if (!plan || !src) { setUrl(null); return; }
    let live = true;
    plantableImg ??= new Promise((ok) => { const im = new Image(); im.onload = () => ok(im); im.onerror = () => ok(null); im.src = `/data/${src}`; });
    const t = setTimeout(() => plantableImg!.then((im) => {
      if (!im || !live) return;
      const [[x0, y0], , [x1, y1]] = b.meta.raster_bounds;  // TL, TR, BR, BL
      const W = im.naturalWidth, H = im.naturalHeight;
      const X0 = mercX(x0), sx = W / (mercX(x1) - X0), Y0 = mercY(y0), sy = H / (Y0 - mercY(y1));
      const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
      const g = cv.getContext("2d")!;
      g.beginPath();
      for (const f of plan.cells.features) {
        f.geometry.coordinates[0].forEach(([lon, lat], i) => { const x = (mercX(lon) - X0) * sx, y = (Y0 - mercY(lat)) * sy; if (i) g.lineTo(x, y); else g.moveTo(x, y); });
        g.closePath();
      }
      g.clip("nonzero");
      g.drawImage(im, 0, 0);
      setUrl(cv.toDataURL("image/png"));
    }), 120);  // the slider re-plans many times a second: draw once it settles
    return () => { live = false; clearTimeout(t); };
  }, [plan?.cells, src, b]);  // eslint-disable-line react-hooks/exhaustive-deps
  return url;
}

/** Colour ramps of the ML manifest legends ({value, color} stops). */
type LegendStop = { value: number; color: string; label?: string };
const legendExpr = (l: LegendStop[], get: unknown) => ["interpolate", ["linear"], get, ...l.flatMap((x) => [x.value, x.color])];
const hexRgb = (h: string) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16));
function legendColor(l: LegendStop[], v: number): string {
  if (v <= l[0].value) return l[0].color;
  for (let k = 1; k < l.length; k++) if (v <= l[k].value) {
    const f = (v - l[k - 1].value) / (l[k].value - l[k - 1].value), a = hexRgb(l[k - 1].color), b = hexRgb(l[k].color);
    return `rgb(${a.map((x, n) => Math.round(x + (b[n] - x) * f)).join(",")})`;
  }
  return l[l.length - 1].color;
}

type PlanCells = NonNullable<ReturnType<typeof useActivePlan>>["cells"];
/** Planned cells binned on a ~0.005 deg grid, for "which planned cell is this point in". */
function cellIndex(cells: PlanCells) {
  const bins = new Map<string, { x0: number; y0: number; x1: number; y1: number; cool: number }[]>();
  for (const f of cells.features) {
    const r = f.geometry.coordinates[0], xs = r.map((c) => c[0]), ys = r.map((c) => c[1]);
    const box = { x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs), y1: Math.max(...ys), cool: f.properties.coolingC };
    for (let i = Math.floor(box.x0 * 200); i <= Math.floor(box.x1 * 200); i++)
      for (let j = Math.floor(box.y0 * 200); j <= Math.floor(box.y1 * 200); j++) { const k = `${i},${j}`; const a = bins.get(k); if (a) a.push(box); else bins.set(k, [box]); }
  }
  return (x: number, y: number) => bins.get(`${Math.floor(x * 200)},${Math.floor(y * 200)}`)?.find((c) => x >= c.x0 && x <= c.x1 && y >= c.y0 && y <= c.y1)?.cool ?? 0;
}
/**
 * Street level, after planting: every building keeps its modelled 10 m anomaly (from the ML tiles), and buildings
 * inside a planned cell lose that cell's modelled cooling. MapLibre cannot tell which planned cell a building is in,
 * so while this view is on the loaded buildings are copied into a GeoJSON source with their colour, rebuilt whenever
 * the map settles. (The tiles may also pack several buildings into one MultiPolygon: each part is drawn on its own.)
 */
type BldgFC = GeoJSON.FeatureCollection<GeoJSON.Polygon, { h: number; c: string }>;
const MAX_BUILDINGS = 60_000;
function useAfterBuildings(ref: React.RefObject<MapRef | null>, on: boolean, after: PlanCells | null, legend: LegendStop[]): BldgFC | null {
  const [fc, setFc] = useState<BldgFC | null>(null);
  useEffect(() => {
    const map = ref.current?.getMap();
    if (!map || !on || !after || !legend.length) { setFc(null); return; }
    let live = true, last = "";
    const coolAt = cellIndex(after);
    const build = () => {
      if (!live || map.getZoom() < 12.6 || !map.getSource("city")) return;
      const feats = map.querySourceFeatures("city", { sourceLayer: "buildings" });
      const sig = `${feats.length}|${map.getZoom().toFixed(1)}|${map.getBounds().toArray().flat().map((v) => v.toFixed(3)).join(",")}`;
      if (sig === last) return;
      last = sig;
      const seen = new Set<string>();
      const out: BldgFC["features"] = [];
      for (const f of feats) {
        const g = f.geometry;
        const polys = (g.type === "Polygon" ? [g.coordinates] : g.type === "MultiPolygon" ? g.coordinates : []) as number[][][][];
        const h = Number(f.properties?.height_m ?? 6), a = Number(f.properties?.anomaly_c ?? 0);
        for (const poly of polys) {
          const ring = poly[0];
          if (!ring?.length) continue;
          const key = `${ring[0][0].toFixed(6)},${ring[0][1].toFixed(6)},${ring.length}`;  // same building from two tiles
          if (seen.has(key)) continue;
          seen.add(key);
          let lx = 0, ly = 0;
          for (const [x, y] of ring) { lx += x; ly += y; }
          out.push({ type: "Feature", geometry: { type: "Polygon", coordinates: poly }, properties: { h, c: legendColor(legend, a - coolAt(lx / ring.length, ly / ring.length)) } });
          if (out.length >= MAX_BUILDINGS) break;
        }
        if (out.length >= MAX_BUILDINGS) break;
      }
      setFc({ type: "FeatureCollection", features: out });
    };
    build();
    map.on("idle", build);
    return () => { live = false; map.off("idle", build); };
  }, [ref, on, after, legend]);
  return fc;
}

// remount the whole map when the basemap changes: simplest way to keep layer order right
function Pane(p: PaneProps) {
  const r = resolveBasemap(p.basemap, p.date);
  const muted = useImageryMuted() && !!BASEMAPS[r].imagery;
  return <PaneInner key={`${r}${muted ? "-muted" : ""}`} {...p} basemap={r} muted={muted} />;
}

function PaneInner(p: PaneProps) {
  const { b, mode, date, vis } = p;
  const bm = BASEMAPS[p.basemap];
  const dark = bm.dark && !p.muted;
  const [style, setStyle] = useState<string | StyleSpecification>(() => styleOf(p.basemap, !!p.muted));
  const [beforeId, setBeforeId] = useState<string | undefined>();
  const [ready, setReady] = useState(false);
  const [hoverId, setHoverId] = useState<string | null>(null);
  const offline = style === OFFLINE_STYLE;
  const [lo, hi] = b.meta.lst_domain_c;
  const drawing = p.tool !== "none";
  const ink = dark ? "#f4f4f5" : "#18181b";
  const halo = dark ? "rgba(0,0,0,.75)" : "rgba(255,255,255,.9)";
  // Plant trees task: planned blocks outlined in the canopy green, the hottest-first plan shaded grey
  const plan = useActivePlan();
  const plantable = usePlantableInPlan(b, plan);
  // "After planting": T runs 0 -> 1 when the Plant panel switches the map to after, and back
  const T = usePlanT(!!plan?.after);
  const gridById = useMemo(() => new Map(b.grid.features.map((f) => [f.properties.id, f.properties])), [b]);
  // modelled cooling per 300 m cell (a 90 m cell is 9% of the 300 m cell around it: area-weighted)
  const coolBy300 = useMemo(() => {
    if (!plan) return null;
    const m = new Map<string, number>();
    for (const { properties: q } of plan.cells.features) m.set(q.parent, (m.get(q.parent) ?? 0) + q.coolingC * (q.res === 90 ? (90 / 300) ** 2 : 1));
    return m;
  }, [plan]);
  // planned cells with their temperature on the date shown; a 90 m cell keeps its own offset from its 300 m cell
  const planDated = useMemo(() => {
    if (!plan) return null;
    return {
      type: "FeatureCollection" as const,
      features: plan.cells.features.map((f) => {
        const q = f.properties, par = gridById.get(q.parent), pd = par?.lst[date];
        const base = q.res === 300 ? (pd ?? q.lst) : pd != null && par ? pd - par.lst_core_mean + q.lst : q.lst;
        return { ...f, properties: { id: q.id, base, cool: q.coolingC } };
      }),
    };
  }, [plan, gridById, date]);
  // 3D: buildings from OpenFreeMap on every basemap, coloured by the 30 m surface temperature under them
  const local = useRef<MapRef | null>(null);
  const tiles = b.meta.street_tiles, wl = b.meta.web_layers ?? {};
  const streetMode = mode === "street", nightMode = mode === "night";
  const streetLegend = useMemo(() => wl.street_heat?.legend ?? [], [wl.street_heat]);
  const wv = useWebView();
  const webOverlay = webLayerFor(b.meta, mode, wv)?.url;
  const streetHeat = streetMode && wv.street === "street_heat";
  const shadeLegend = useMemo(() => wl.street_shade?.legend ?? [], [wl.street_shade]);
  const afterBldg = useAfterBuildings(local, ready && !offline && !!tiles && p.is3D && streetHeat && T >= 1, T >= 1 && plan ? plan.cells : null, streetLegend);
  // Heatwave task: the listed facilities hotter than the city; Plant task: every facility inside a planned cell.
  // Coloured by how much hotter their surroundings are.
  const act = useActiveSites();
  // Parks task: every park coloured by its card; Heatwave task: the shaded refuges
  const ap = useActiveParks();
  const parksOn = !!ap;
  const siteGeo = useMemo(() => ({
    type: "FeatureCollection" as const,
    features: (act?.sites ?? []).map((x) => ({ type: "Feature" as const, geometry: { type: "Point" as const, coordinates: [x.lon, x.lat] },
      properties: { id: x.id, a: x.anomaly_c ?? 0, name: x.name ?? "", kind: x.kind, district: x.district, canopy: x.canopy ?? 0, hot: x.hot_freq ?? 0 } })),
  }), [act?.sites]);

  // Show data layers as soon as the style JSON is parsed - never wait for basemap tiles
  // (isStyleLoaded()/"load" also wait for every tile, so a slow tile server left the map empty).
  const onStyleData = useCallback((e: { target: maplibregl.Map }) => {
    if (ready) return;
    let layers: { id: string; type: string }[] | undefined;
    try { layers = e.target.getStyle()?.layers; } catch { return; }
    if (!layers?.length) return;
    setBeforeId(layers.find((l) => l.type === "symbol")?.id ?? layers.find((l) => l.id === "labels")?.id);
    // the Streets style has its own 3D buildings; ours (below) replace them on every basemap
    for (const l of layers) if (l.type === "fill-extrusion" && !["grid-3d", "bldg-3d", "bldg-after"].includes(l.id)) e.target.setLayoutProperty(l.id, "visibility", "none");
    setReady(true);
  }, [ready]);
  useEffect(() => { const t = setTimeout(() => setReady(true), 2500); return () => clearTimeout(t); }, []);

  const tCol = `t_${date}`;
  const cityMedian = b.meta.scenes.find((s) => s.date === date)?.city_median_c ?? b.meta.city_stats.lst_median_c;
  const makeColor = useCallback((v: unknown) => {
    const dated = (expr: unknown) => ["case", ["has", tCol], expr, "rgba(0,0,0,0)"];  // no clear pixel in the cell on this date
    if (mode === "anomaly") return dated(rampExpression(TEMP_DIV, -8, 8, ["-", v, cityMedian]));
    if (mode === "ndvi") return rampExpression(NDVI_SEQ, 0, 0.7, ["get", "ndvi"]);
    if (mode === "priority") return rampExpression(PRIORITY_SEQ, 0, 100, ["get", "priority"]);
    if (mode === "none" || mode === "rgb" || mode === "night" || mode === "street") return "#000";
    if (mode === "persistence") return rampExpression(PERSIST_SEQ, 0, 1, ["get", "hot_freq"]);
    return dated(rampExpression(TEMP_SEQ, lo, hi, v));
  }, [mode, tCol, lo, hi, cityMedian]);
  const color = useMemo(() => makeColor(["get", tCol]), [makeColor, tCol]);
  // 3D columns: the 300 m cells of a plan sink by their modelled cooling as T goes to 1
  const val3d = useMemo(() => {
    if (!coolBy300?.size || T <= 0) return ["get", tCol];
    return ["-", ["get", tCol], ["*", T, ["match", ["get", "id"], ...[...coolBy300].flat(), 0]]];
  }, [coolBy300, T, tCol]);

  // fill-extrusion ignores the alpha channel, so "transparent" classes would render as black columns in 3D:
  // give unclassified cells a neutral grey instead.
  const neutral = dark ? "#3f3f46" : "#d9d6ce";
  const color3d = useMemo(() => JSON.parse(JSON.stringify(makeColor(val3d)).replaceAll('"rgba(0,0,0,0)"', `"${neutral}"`)), [makeColor, val3d, neutral]);
  // planned cells after planting, in 2D: the same scale as the map (anomaly scale in Anomaly, else temperature)
  const afterColor = useMemo(() => {
    const v = ["-", ["get", "base"], ["*", T, ["get", "cool"]]];
    return mode === "anomaly" ? rampExpression(TEMP_DIV, -8, 8, ["-", v, cityMedian]) : rampExpression(TEMP_SEQ, lo, hi, v);
  }, [T, mode, cityMedian, lo, hi]);
  // Surface temp. is drawn either as 300 m cells (same look as the other views) or as the 30 m raster
  const lstCells = mode === "lst" && p.lstRes === "cells";
  // 3D: the heat stays on the ground. Columns stand at city zoom; from zoom ~13 the ground shows the 30 m raster
  // (Surface temp.) or the cells (other layers) under the buildings.
  const flat = mode === "none" || mode === "rgb" || nightMode || streetMode;
  const fade = (lo: number, hi: number) => ["interpolate", ["linear"], ["zoom"], 12.2, lo, 13, hi];
  const gridOpacity: unknown = flat ? 0 : !p.is3D ? (mode === "lst" && !lstCells ? 0 : p.opacity) : mode === "lst" ? fade(p.opacity, 0) : p.opacity;
  const rasterOpacity: unknown = mode !== "lst" ? 0 : !p.is3D ? (lstCells ? 0 : p.opacity) : fade(0, p.opacity);
  const rgbUrl = b.meta.scenes.find((s) => s.date === date)?.rgb;

  const onMove = (e: MapLayerMouseEvent) => {
    p.draw.move(e);
    if (drawing) { setHoverId(null); p.onHover(null); return; }
    const pk = e.features?.find((x) => x.layer.id === "park-fill");
    if (pk && !e.features?.some((x) => x.layer.id === "site-dot")) { setHoverId(null); p.onHover({ park: pk.properties as ParkProps, x: e.point.x, y: e.point.y }); return; }
    const st = e.features?.find((x) => x.layer.id === "street-line");
    if (st) { setHoverId(null); p.onHover({ street: st.properties as StreetHover, x: e.point.x, y: e.point.y }); return; }
    const site = e.features?.find((x) => x.layer.id === "site-dot");
    if (site) { setHoverId(null); p.onHover({ site: site.properties as SiteHover, x: e.point.x, y: e.point.y }); return; }
    const pl = e.features?.find((x) => x.layer.id === "plan-hit");
    if (pl) {
      const q = pl.properties as Record<string, unknown>;
      setHoverId(null);
      p.onHover({ plan: { ...(q as unknown as PlanHover), water_m: q.water_m == null || q.water_m === "null" ? null : Number(q.water_m) }, x: e.point.x, y: e.point.y });
      return;
    }
    const f = e.features?.find((x) => x.layer.id === "grid-hit");
    if (!f) { setHoverId(null); p.onHover(null); return; }
    const props = f.properties as Record<string, unknown>;
    const cell = { ...props, lst: typeof props.lst === "string" ? JSON.parse(props.lst as string) : props.lst } as CellProps;
    setHoverId(cell.id);
    p.onHover({ cell, x: e.point.x, y: e.point.y });
  };

  return (
    <MapGL
      ref={(r) => { local.current = r; if (p.primary) (p.mapRef as React.MutableRefObject<MapRef | null>).current = r; }}
      {...p.view}
      onMove={(e) => p.setView(e.viewState)}
      mapStyle={style}
      onStyleData={onStyleData}
      onLoad={onStyleData}
      onError={(e) => { if (!ready && !offline && typeof style === "string" && /style|fetch|Failed/i.test(String(e.error?.message))) setStyle(OFFLINE_STYLE); }}
      interactiveLayerIds={ready ? ["hotspot-hit", "grid-hit", ...(plan ? ["plan-hit"] : []), ...(act ? ["site-dot"] : []), ...(parksOn ? ["park-fill"] : []), ...(streetMode && tiles && !offline ? ["street-line"] : [])] : []}
      onMouseMove={onMove}
      onMouseDown={p.draw.down}
      onMouseUp={p.draw.up}
      onDblClick={p.draw.dbl}
      onMouseLeave={() => { setHoverId(null); p.onHover(null); }}
      onClick={(e) => {
        if (p.draw.click(e) || drawing) return;
        const hs = e.features?.find((x) => x.layer.id === "hotspot-hit");
        if (hs) { p.onInspect(String(hs.properties?.id)); return; }
        const f = e.features?.find((x) => x.layer.id === "grid-hit");
        p.onSelect(f ? String(f.properties?.district) : null);
      }}
      dragPan={p.tool !== "rect"}
      doubleClickZoom={!drawing}
      cursor={drawing ? "crosshair" : hoverId ? "pointer" : "grab"}
      minZoom={9} maxZoom={17} maxPitch={70}
      maxBounds={[b.meta.bounds[0] - 0.4, b.meta.bounds[1] - 0.3, b.meta.bounds[2] + 0.4, b.meta.bounds[3] + 0.3]}
      attributionControl={{ compact: true, customAttribution: b.meta.attribution.join(" · ") }}
    >
      {p.primary && <NavigationControl position="bottom-right" visualizePitch />}
      {p.primary && <ScaleControl position="bottom-right" />}
      {ready && (
        <>
          <Source key={`lst-${date}`} id="lst" type="image" url={rasterUrl(date)} coordinates={b.meta.raster_bounds}>
            <Layer id="lst" type="raster" beforeId={beforeId} paint={{ "raster-opacity": rasterOpacity as never, "raster-resampling": "nearest", "raster-fade-duration": 0 }} />
          </Source>
          {mode === "rgb" && rgbUrl && (
            <Source key={`rgb-${date}`} id="rgb" type="image" url={`/data/${rgbUrl}`} coordinates={b.meta.raster_bounds}>
              <Layer id="rgb" type="raster" beforeId={beforeId} paint={{ "raster-opacity": 1, "raster-fade-duration": 0 }} />
            </Source>
          )}
          {webOverlay && (
            <Source key={webOverlay} id="web-overlay" type="image" url={webOverlay} coordinates={b.meta.raster_bounds}>
              <Layer id="web-overlay" type="raster" beforeId={beforeId} paint={{ "raster-opacity": p.opacity, "raster-resampling": "nearest", "raster-fade-duration": 0 }} />
            </Source>
          )}
          <Source id="grid" type="geojson" data={b.grid} promoteId="id">
            <Layer id="grid-fill" type="fill" beforeId={beforeId} paint={{ "fill-color": color as never, "fill-opacity": gridOpacity as never }} />
            <Layer id="grid-3d" type="fill-extrusion" layout={{ visibility: p.is3D && !flat ? "visible" : "none" }}
                   maxzoom={13.1}
                   paint={{ "fill-extrusion-color": color3d as never, "fill-extrusion-opacity": ["interpolate", ["linear"], ["zoom"], 12.2, 0.92, 13, 0] as never,
                            "fill-extrusion-height": ["*", ["max", 0, ["-", ["coalesce", val3d, cityMedian], cityMedian]], COLUMN_M_PER_C] as never, "fill-extrusion-base": 0 }} />
            <Layer id="grid-hit" type="fill" paint={{ "fill-color": "#000", "fill-opacity": 0 }} />
            <Layer id="grid-hover" type="line" filter={["==", ["get", "id"], hoverId ?? ""]} paint={{ "line-color": ink, "line-width": 1.5 }} />
          </Source>
          {/* Plant task: 30 m open ground inside the planned cells, where trees could go (below the labels, above the heat colours) */}
          {plan && plantable && (
            <Source id="plantable" type="image" url={plantable} coordinates={b.meta.raster_bounds}>
              <Layer id="plantable" type="raster" beforeId={beforeId} minzoom={11.5}
                     paint={{ "raster-opacity": ["interpolate", ["linear"], ["zoom"], 11.5, 0, 12.5, 1] as never, "raster-resampling": "nearest", "raster-fade-duration": 0 }} />
            </Source>
          )}
          {plan?.compare && (
            <Source id="plan-cmp" type="geojson" data={plan.compare}>
              <Layer id="plan-compare" type="fill" paint={{ "fill-color": dark ? "#e3e1db" : "#45423b", "fill-opacity": 0.55 }} />
            </Source>
          )}
          {planDated && (
            <Source id="plan-after" type="geojson" data={planDated}>
              <Layer id="plan-after" type="fill" beforeId="site-dot" layout={{ visibility: T > 0 && !flat ? "visible" : "none" }} paint={{ "fill-color": afterColor as never, "fill-opacity": 0.95 }} />
            </Source>
          )}
          {plan && (
            <Source id="plan" type="geojson" data={plan.cells}>
              <Layer id="plan-hit" type="fill" paint={{ "fill-color": "#2f8f4e", "fill-opacity": ["interpolate", ["linear"], ["zoom"], 12, 0.12, 13, 0] as never }} />
              <Layer id="plan-casing" type="line" layout={{ "line-join": "round" }} paint={{ "line-color": dark ? "#000" : "#fff", "line-width": plan.res === 90 ? 3 : 4.5 }} />
              <Layer id="plan-line" type="line" layout={{ "line-join": "round" }} paint={{ "line-color": "#2f8f4e", "line-width": plan.res === 90 ? 1.6 : 2.2 }} />
              <Layer id="plan-focus" type="line" filter={["==", ["get", "id"], plan.focus ?? ""]} layout={{ "line-join": "round" }} paint={{ "line-color": ink, "line-width": 3.5 }} />
            </Source>
          )}
          {!offline && tiles && (
            // the ML team's tiles: every building with a height (OSM, else GHSL 100 m mean, else a default by type)
            // and its modelled 10 m anomaly; every street piece with heat, shade and shade-first priority
            <Source id="city" type="vector" tiles={tiles.tiles.map((t) => `${location.origin}${t}`)} minzoom={tiles.minzoom} maxzoom={tiles.maxzoom}>
              <Layer id="street-line" type="line" source-layer="streets" layout={{ visibility: streetMode ? "visible" : "none", "line-cap": "round" }}
                     paint={{ "line-width": ["interpolate", ["linear"], ["zoom"], 12, 0.6, 16, 4] as never,
                              "line-color": (streetHeat || !shadeLegend.length
                                ? ["match", ["get", "heat_class"], "cool", "#2166ac", "mild", "#92c5de", "warm", "#fdae61", "hot", "#d7301f", "very hot", "#7f0000", "#999"]
                                : legendExpr(shadeLegend, ["/", ["coalesce", ["get", "shade_pct"], 0], 100])) as never }} />
              <Layer id="bldg-3d" type="fill-extrusion" source-layer="buildings" minzoom={12.6}
                     layout={{ visibility: p.is3D && !afterBldg ? "visible" : "none" }}
                     paint={{
                       "fill-extrusion-color": (streetHeat && streetLegend.length ? legendExpr(streetLegend, ["coalesce", ["get", "anomaly_c"], 0]) : dark ? "#6b6a66" : "#d9d6ce") as never,
                       "fill-extrusion-height": ["coalesce", ["get", "height_m"], 6] as never, "fill-extrusion-base": 0,
                       "fill-extrusion-opacity": ["interpolate", ["linear"], ["zoom"], 12.6, 0, 13.4, 0.95] as never,
                     }} />
            </Source>
          )}
          {!offline && !tiles && (
            <Source id="bldg" type="vector" url="https://tiles.openfreemap.org/planet">
              <Layer id="bldg-3d" type="fill-extrusion" source-layer="building" minzoom={12.6} layout={{ visibility: p.is3D ? "visible" : "none" }}
                     paint={{ "fill-extrusion-color": dark ? "#6b6a66" : "#d9d6ce", "fill-extrusion-height": ["coalesce", ["get", "render_height"], 6] as never,
                              "fill-extrusion-base": ["coalesce", ["get", "render_min_height"], 0] as never,
                              "fill-extrusion-opacity": ["interpolate", ["linear"], ["zoom"], 12.6, 0, 13.4, 0.95] as never }} />
            </Source>
          )}
          {afterBldg && (
            <Source id="bldg-after" type="geojson" data={afterBldg}>
              <Layer id="bldg-after" type="fill-extrusion" minzoom={12.6}
                     paint={{ "fill-extrusion-color": ["get", "c"] as never, "fill-extrusion-height": ["get", "h"] as never, "fill-extrusion-base": 0,
                              "fill-extrusion-opacity": ["interpolate", ["linear"], ["zoom"], 12.6, 0, 13.4, 0.95] as never }} />
            </Source>
          )}
          <Source id="districts" type="geojson" data={b.districts}>
            <Layer id="district-line" type="line" layout={{ visibility: vis.districts ? "visible" : "none" }} paint={{ "line-color": ink, "line-width": 0.9, "line-opacity": 0.5 }} />
            <Layer id="district-selected" type="line" filter={["==", ["get", "name"], p.selected ?? ""]} paint={{ "line-color": ink, "line-width": 2.6 }} />
          </Source>
          <Source id="hotspots" type="geojson" data={b.hotspots}>
            <Layer id="hotspot-casing" type="line" layout={{ visibility: vis.hotspots ? "visible" : "none" }} paint={{ "line-color": dark ? "#000" : "#fff", "line-width": 3.2, "line-opacity": 0.8 }} />
            <Layer id="hotspot-line" type="line" layout={{ visibility: vis.hotspots ? "visible" : "none" }} paint={{ "line-color": dark ? "#fff" : "#111", "line-width": 1.3 }} />
            <Layer id="hotspot-hit" type="fill" layout={{ visibility: vis.hotspots ? "visible" : "none" }} paint={{ "fill-color": "#f59e0b", "fill-opacity": ["case", ["==", ["get", "id"], p.inspect ?? ""], 0.18, 0] }} />
            <Layer id="hotspot-focus" type="line" filter={["==", ["get", "id"], p.inspect ?? ""]} paint={{ "line-color": "#f59e0b", "line-width": 3.2 }} />
          </Source>
          <Source id="refs" type="geojson" data={b.reference_zones}>
            <Layer id="ref-dot" type="circle" layout={{ visibility: vis.refs ? "visible" : "none" }}
                   paint={{ "circle-radius": 5, "circle-color": ["match", ["get", "expected"], "expected_hot", "#7f3b34", "#0e7490"], "circle-stroke-color": "#fff", "circle-stroke-width": 2 }} />
            {!offline && <Layer id="ref-label" type="symbol" minzoom={11.5} layout={{ visibility: vis.refs ? "visible" : "none", "text-field": ["get", "name"], "text-font": ["Noto Sans Regular"], "text-size": 11, "text-offset": [0, 1.1], "text-anchor": "top" }}
                   paint={{ "text-color": ink, "text-halo-color": halo, "text-halo-width": 1.5 }} />}
          </Source>
          {!offline && (
            <Source id="district-labels" type="geojson" data={p.labels}>
              <Layer id="district-label" type="symbol" layout={{ visibility: vis.districts ? "visible" : "none", "text-field": ["upcase", ["get", "name"]], "text-font": ["Noto Sans Bold"], "text-size": 10.5, "text-letter-spacing": 0.12 }}
                     paint={{ "text-color": ink, "text-halo-color": halo, "text-halo-width": 1.6 }} />
            </Source>
          )}
          {ap && (
            <Source id="parks" type="geojson" data={ap.parks}>
              <Layer id="park-fill" type="fill" filter={ap.colorBy === "refuge" ? ["==", ["get", "refuge"], "shaded refuge"] : ["has", "id"]}
                     paint={{ "fill-color": (ap.colorBy === "refuge" ? REFUGE_COLOR
                              : ["case", ["!", ["get", "resolved"]], PARK_COLORS.unknown, ["get", "cools"], PARK_COLORS.cools, PARK_COLORS.warm]) as never,
                              "fill-opacity": ["interpolate", ["linear"], ["zoom"], 10, 0.92, 15, 0.8] as never }} />
              <Layer id="park-line" type="line" filter={ap.colorBy === "refuge" ? ["==", ["get", "refuge"], "shaded refuge"] : ["has", "id"]}
                     paint={{ "line-color": dark ? "#000" : "#fff", "line-width": 1.2, "line-opacity": 0.95 }} />
              <Layer id="park-focus" type="line" filter={["==", ["get", "id"], ap.focus ?? ""]} paint={{ "line-color": ink, "line-width": 2.6 }} />
            </Source>
          )}
          <Source id="sites" type="geojson" data={siteGeo}>
            <Layer id="site-dot" type="circle" filter={act?.all ? ["has", "id"] : [">=", ["get", "a"], 0]}
                   paint={{ "circle-radius": ["interpolate", ["linear"], ["zoom"], 10, 3, 14, 6] as never, "circle-color": (act?.all ? rampExpression(TEMP_DIV, -4, 4, ["get", "a"]) : rampExpression(TEMP_DIV.slice(5), 0, 4, ["get", "a"])) as never,
                            "circle-stroke-color": "#fff", "circle-stroke-width": 1.5 }} />
            <Layer id="site-focus" type="circle" filter={["==", ["get", "id"], act?.focus ?? ""]}
                   paint={{ "circle-radius": 11, "circle-color": "rgba(0,0,0,0)", "circle-stroke-color": ink, "circle-stroke-width": 2.5 }} />
            {!offline && <Layer id="site-label" type="symbol" filter={["==", ["get", "id"], act?.focus ?? ""]}
                   layout={{ "text-field": ["get", "name"], "text-font": ["Noto Sans Bold"], "text-size": 12, "text-offset": [0, 1.4], "text-anchor": "top" }}
                   paint={{ "text-color": ink, "text-halo-color": halo, "text-halo-width": 1.6 }} />}
          </Source>
          <Source id="selections" type="geojson" data={p.selGeo}>
            <Layer id="sel-fill" type="fill" filter={["==", ["geometry-type"], "Polygon"]} paint={{ "fill-color": ["get", "color"], "fill-opacity": 0.08 }} />
            <Layer id="sel-casing" type="line" filter={["==", ["geometry-type"], "Polygon"]} paint={{ "line-color": "#fff", "line-width": 4.5, "line-opacity": 0.9 }} />
            <Layer id="sel-line" type="line" filter={["==", ["geometry-type"], "Polygon"]} paint={{ "line-color": ["get", "color"], "line-width": 2.2, "line-dasharray": [2, 1.2] }} />
            <Layer id="sel-badge" type="circle" filter={["==", ["geometry-type"], "Point"]} paint={{ "circle-radius": 11, "circle-color": ["get", "color"], "circle-stroke-color": "#fff", "circle-stroke-width": 2 }} />
            {!offline && <Layer id="sel-letter" type="symbol" filter={["==", ["geometry-type"], "Point"]} layout={{ "text-field": ["get", "id"], "text-font": ["Noto Sans Bold"], "text-size": 12, "text-allow-overlap": true }} paint={{ "text-color": "#fff" }} />}
          </Source>
          {p.draftGeo && (
            <Source id="draft" type="geojson" data={p.draftGeo}>
              <Layer id="draft-line" type="line" filter={["==", ["geometry-type"], "LineString"]} paint={{ "line-color": "#4f46e5", "line-width": 2, "line-dasharray": [1.5, 1] }} />
              <Layer id="draft-pts" type="circle" filter={["==", ["geometry-type"], "Point"]} paint={{ "circle-radius": 4, "circle-color": "#fff", "circle-stroke-color": "#4f46e5", "circle-stroke-width": 2 }} />
            </Source>
          )}
        </>
      )}
    </MapGL>
  );
}
