import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import MapGL, { Layer, Source, NavigationControl, ScaleControl, type MapRef, type ViewState, type MapLayerMouseEvent } from "react-map-gl/maplibre";
import type { StyleSpecification } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import type { Bundle, CellProps } from "../lib/data";
import { rasterUrl } from "../lib/data";
import { NDVI_SEQ, PERSIST_SEQ, PRIORITY_SEQ, TEMP_DIV, TEMP_SEQ, fmt, rampExpression } from "../lib/colors";
import { SEL_COLORS, type Selection } from "../lib/area";

export type Mode = "none" | "rgb" | "lst" | "anomaly" | "ndvi" | "persistence" | "priority";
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

// ------------------------------------------------------------------ basemaps
const GLYPHS = "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf";
// CARTO raster labels now return an "API KEY REQUIRED" watermark; Esri reference labels are keyless
const PLACE_LABELS = ["https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"];
function rasterStyle(tiles: string[], attribution: string, labels?: string[]): StyleSpecification {
  return {
    version: 8, glyphs: GLYPHS,
    sources: { base: { type: "raster", tiles, tileSize: 256, attribution, maxzoom: 18 }, ...(labels ? { labels: { type: "raster" as const, tiles: labels, tileSize: 256, attribution: "Labels © Esri" } } : {}) },
    layers: [{ id: "base", type: "raster", source: "base" }, ...(labels ? [{ id: "labels", type: "raster" as const, source: "labels" }] : [])],
  };
}
export const BASEMAPS: Record<string, { label: string; style: string | StyleSpecification; dark: boolean }> = {
  light: { label: "Light", style: "https://tiles.openfreemap.org/styles/positron", dark: false },
  streets: { label: "Streets", style: "https://tiles.openfreemap.org/styles/liberty", dark: false },
  dark: { label: "Dark", style: "https://tiles.openfreemap.org/styles/dark", dark: true },
  satellite: { label: "Satellite", dark: true, style: rasterStyle(["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"], "Imagery © Esri, Maxar, Earthstar Geographics", PLACE_LABELS) },
  ...Object.fromEntries(S2_YEARS.map((y) => [`s2_${y}`, {
    label: `Sentinel-2 ${y}`, dark: true,
    style: rasterStyle([`https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless${y === 2016 ? "" : `-${y}`}_3857/default/g/{z}/{y}/{x}.jpg`],
      `Sentinel-2 cloudless ${y} by EOX IT Services GmbH (contains modified Copernicus Sentinel data ${y})`, PLACE_LABELS),
  }])),
};
export const MODE_LABELS: Record<Mode, string> = { none: "Map only", rgb: "Landsat true colour", lst: "Surface temp.", anomaly: "Anomaly", ndvi: "Vegetation", persistence: "Persistence", priority: "Priority" };
const OFFLINE_STYLE: StyleSpecification = { version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": "#efeee9" } }] };

type Hover = { cell: CellProps; x: number; y: number; date: string; median?: number } | null;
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
                onHover={(h) => setHover(h && p.tool === "none" ? { ...h, date: side.date, median: b.meta.scenes.find((s) => s.date === side.date)?.city_median_c } : null)} />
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

function Tooltip({ h }: { h: NonNullable<Hover> }) {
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
      </div>
    </div>
  );
}

type DrawHandlers = { down: (e: MapLayerMouseEvent) => void; move: (e: MapLayerMouseEvent) => void; up: (e: MapLayerMouseEvent) => void; click: (e: MapLayerMouseEvent) => boolean; dbl: (e: MapLayerMouseEvent) => void };
type PaneProps = Props & {
  view: ViewState; setView: (v: ViewState) => void; primary: boolean; labels: GeoJSON.FeatureCollection;
  selGeo: GeoJSON.FeatureCollection; draftGeo: GeoJSON.FeatureCollection | null; draw: DrawHandlers;
  onHover: (h: { cell: CellProps; x: number; y: number } | null) => void;
};

// remount the whole map when the basemap changes: simplest way to keep layer order right
function Pane(p: PaneProps) { const r = resolveBasemap(p.basemap, p.date); return <PaneInner key={r} {...p} basemap={r} />; }

function PaneInner(p: PaneProps) {
  const { b, mode, date, vis } = p;
  const bm = BASEMAPS[p.basemap];
  const [style, setStyle] = useState<string | StyleSpecification>(bm.style);
  const [beforeId, setBeforeId] = useState<string | undefined>();
  const [ready, setReady] = useState(false);
  const [hoverId, setHoverId] = useState<string | null>(null);
  const offline = style === OFFLINE_STYLE;
  const [lo, hi] = b.meta.lst_domain_c;
  const drawing = p.tool !== "none";
  const ink = bm.dark ? "#f4f4f5" : "#18181b";
  const halo = bm.dark ? "rgba(0,0,0,.75)" : "rgba(255,255,255,.9)";

  // Show data layers as soon as the style JSON is parsed - never wait for basemap tiles
  // (isStyleLoaded()/"load" also wait for every tile, so a slow tile server left the map empty).
  const onStyleData = useCallback((e: { target: maplibregl.Map }) => {
    if (ready) return;
    let layers: { id: string; type: string }[] | undefined;
    try { layers = e.target.getStyle()?.layers; } catch { return; }
    if (!layers?.length) return;
    setBeforeId(layers.find((l) => l.type === "symbol")?.id ?? layers.find((l) => l.id === "labels")?.id);
    setReady(true);
  }, [ready]);
  useEffect(() => { const t = setTimeout(() => setReady(true), 2500); return () => clearTimeout(t); }, []);

  const tCol = `t_${date}`;
  const cityMedian = b.meta.scenes.find((s) => s.date === date)?.city_median_c ?? b.meta.city_stats.lst_median_c;
  const color = useMemo(() => {
    const dated = (expr: unknown) => ["case", ["has", tCol], expr, "rgba(0,0,0,0)"];  // no clear pixel in the cell on this date
    if (mode === "anomaly") return dated(rampExpression(TEMP_DIV, -8, 8, ["-", ["get", tCol], cityMedian]));
    if (mode === "ndvi") return rampExpression(NDVI_SEQ, 0, 0.7, ["get", "ndvi"]);
    if (mode === "priority") return rampExpression(PRIORITY_SEQ, 0, 100, ["get", "priority"]);
    if (mode === "none" || mode === "rgb") return "#000";
    if (mode === "persistence") return rampExpression(PERSIST_SEQ, 0, 1, ["get", "hot_freq"]);
    return dated(rampExpression(TEMP_SEQ, lo, hi, ["get", tCol]));
  }, [mode, tCol, lo, hi, cityMedian]);

  // fill-extrusion ignores the alpha channel, so "transparent" classes would render as black columns in 3D:
  // give unclassified cells a neutral grey instead.
  const neutral = bm.dark ? "#3f3f46" : "#d9d6ce";
  const color3d = useMemo(() => JSON.parse(JSON.stringify(color).replaceAll('"rgba(0,0,0,0)"', `"${neutral}"`)), [color, neutral]);
  // Surface temp. is drawn either as 300 m cells (same look as the other views) or as the 30 m raster
  const lstCells = mode === "lst" && p.lstRes === "cells";
  const gridOpacity = p.is3D || mode === "none" || mode === "rgb" || (mode === "lst" && !lstCells) ? 0 : p.opacity;
  const rasterOpacity = p.is3D ? 0 : mode === "lst" && !lstCells ? p.opacity : 0;
  const rgbUrl = b.meta.scenes.find((s) => s.date === date)?.rgb;

  const onMove = (e: MapLayerMouseEvent) => {
    p.draw.move(e);
    const f = e.features?.find((x) => x.layer.id === "grid-hit");
    if (!f || drawing) { setHoverId(null); p.onHover(null); return; }
    const props = f.properties as Record<string, unknown>;
    const cell = { ...props, lst: typeof props.lst === "string" ? JSON.parse(props.lst as string) : props.lst } as CellProps;
    setHoverId(cell.id);
    p.onHover({ cell, x: e.point.x, y: e.point.y });
  };

  return (
    <MapGL
      ref={p.primary ? p.mapRef : undefined}
      {...p.view}
      onMove={(e) => p.setView(e.viewState)}
      mapStyle={style}
      onStyleData={onStyleData}
      onLoad={onStyleData}
      onError={(e) => { if (!ready && !offline && typeof style === "string" && /style|fetch|Failed/i.test(String(e.error?.message))) setStyle(OFFLINE_STYLE); }}
      interactiveLayerIds={ready ? ["hotspot-hit", "grid-hit"] : []}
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
            <Layer id="lst" type="raster" beforeId={beforeId} paint={{ "raster-opacity": rasterOpacity, "raster-resampling": "nearest", "raster-fade-duration": 0 }} />
          </Source>
          {mode === "rgb" && rgbUrl && (
            <Source key={`rgb-${date}`} id="rgb" type="image" url={`/data/${rgbUrl}`} coordinates={b.meta.raster_bounds}>
              <Layer id="rgb" type="raster" beforeId={beforeId} paint={{ "raster-opacity": 1, "raster-fade-duration": 0 }} />
            </Source>
          )}
          <Source id="grid" type="geojson" data={b.grid} promoteId="id">
            <Layer id="grid-fill" type="fill" beforeId={beforeId} paint={{ "fill-color": color as never, "fill-opacity": gridOpacity }} />
            <Layer id="grid-3d" type="fill-extrusion" layout={{ visibility: p.is3D && mode !== "none" && mode !== "rgb" ? "visible" : "none" }}
                   paint={{ "fill-extrusion-color": color3d as never, "fill-extrusion-opacity": 0.92,
                            "fill-extrusion-height": ["*", ["max", 0, ["-", ["coalesce", ["get", tCol], lo - 2], lo - 2]], 70] as never, "fill-extrusion-base": 0 }} />
            <Layer id="grid-hit" type="fill" paint={{ "fill-color": "#000", "fill-opacity": 0 }} />
            <Layer id="grid-hover" type="line" filter={["==", ["get", "id"], hoverId ?? ""]} paint={{ "line-color": ink, "line-width": 1.5 }} />
          </Source>
          <Source id="districts" type="geojson" data={b.districts}>
            <Layer id="district-line" type="line" layout={{ visibility: vis.districts ? "visible" : "none" }} paint={{ "line-color": ink, "line-width": 0.9, "line-opacity": 0.5 }} />
            <Layer id="district-selected" type="line" filter={["==", ["get", "name"], p.selected ?? ""]} paint={{ "line-color": ink, "line-width": 2.6 }} />
          </Source>
          <Source id="hotspots" type="geojson" data={b.hotspots}>
            <Layer id="hotspot-casing" type="line" layout={{ visibility: vis.hotspots && !p.is3D ? "visible" : "none" }} paint={{ "line-color": bm.dark ? "#000" : "#fff", "line-width": 3.2, "line-opacity": 0.8 }} />
            <Layer id="hotspot-line" type="line" layout={{ visibility: vis.hotspots && !p.is3D ? "visible" : "none" }} paint={{ "line-color": bm.dark ? "#fff" : "#111", "line-width": 1.3 }} />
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
