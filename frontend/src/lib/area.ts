// Area selections: user-drawn polygons (rectangle / polygon) or districts, summarised from grid cells.
import type { Bundle, CellProps } from "./data";

export type Selection = { id: "A" | "B"; name: string; ring: [number, number][]; source: "rect" | "poly" | "district" };
export const SEL_COLORS: Record<string, string> = { A: "#4f46e5", B: "#0d9488" };

export function pointInRing(x: number, y: number, ring: [number, number][]) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

const centroidCache = new WeakMap<object, [number, number]>();
function cellCentroid(f: Bundle["grid"]["features"][number]): [number, number] {
  let c = centroidCache.get(f);
  if (!c) { const r = f.geometry.coordinates[0]; c = [(r[0][0] + r[2][0]) / 2, (r[0][1] + r[2][1]) / 2]; centroidCache.set(f, c); }
  return c;
}

export function cellsIn(b: Bundle, ring: [number, number][]): CellProps[] {
  let [x0, y0, x1, y1] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const [x, y] of ring) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  const inside = b.grid.features.filter((f) => { const [x, y] = cellCentroid(f); return x >= x0 && x <= x1 && y >= y0 && y <= y1 && pointInRing(x, y, ring); });
  if (inside.length) return inside.map((f) => f.properties);
  // an area smaller than one cell (most hotspot patches are): use the cell it lies in
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const host = b.grid.features.find((f) => pointInRing(cx, cy, f.geometry.coordinates[0] as [number, number][]));
  return host ? [host.properties] : [];
}

const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN);
function quantile(a: number[], q: number) {
  if (!a.length) return NaN;
  const s = [...a].sort((x, y) => x - y); const i = (s.length - 1) * q; const lo = Math.floor(i);
  return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (i - lo);
}

export type AreaSummary = {
  n: number; area_km2: number; cellIds: string[];
  byDate: Record<string, { median: number; p90: number; mean: number }>;
  lst_core_mean: number; anomaly_urban: number; anomaly_green: number; hot_freq: number; hotspot_share: number;
  ndvi: number; ndbi: number; building_density: number; canopy: number; park_dist_m: number; population: number; priority: number;
  actions: Record<string, number>; surfaces: Record<string, number>; values: number[];
  /** mean model-implied LST change at each step of b.whatif.steps (0 at step 0) */
  whatif: number[];
};

export function summarize(b: Bundle, cells: CellProps[]): AreaSummary {
  const dates = b.meta.scenes.map((s) => s.date);
  const byDate: AreaSummary["byDate"] = {};
  for (const d of dates) { const v = cells.map((c) => c.lst[d]).filter(Number.isFinite); byDate[d] = { median: quantile(v, 0.5), p90: quantile(v, 0.9), mean: mean(v) }; }
  const count = (k: "action" | "surface") => cells.reduce<Record<string, number>>((a, c) => ((a[c[k]] = (a[c[k]] ?? 0) + 1), a), {});
  const m = (k: keyof CellProps) => mean(cells.map((c) => c[k] as number).filter((v) => v != null && Number.isFinite(v)));
  return {
    n: cells.length, area_km2: (cells.length * b.meta.grid_cell_m ** 2) / 1e6, cellIds: cells.map((c) => c.id), byDate,
    lst_core_mean: m("lst_core_mean"), anomaly_urban: m("anomaly_urban"), anomaly_green: m("anomaly_green"), hot_freq: m("hot_freq"),
    hotspot_share: m("hotspot_share"),
    ndvi: m("ndvi"), ndbi: m("ndbi"), building_density: m("building_density"), canopy: m("canopy"), park_dist_m: m("park_dist_m"),
    population: cells.reduce((s, c) => s + c.population, 0), priority: m("priority"),
    actions: count("action"), surfaces: count("surface"), values: cells.map((c) => c.lst_core_mean),
    whatif: b.whatif.steps.map((s) => (s === 0 ? 0 : m(`wi${s}` as keyof CellProps))),
  };
}

export function districtRing(b: Bundle, name: string): [number, number][] | null {
  const f = b.districts.features.find((x) => x.properties.name === name);
  if (!f) return null;
  const polys = f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates;
  const biggest = polys.reduce((a, p) => (p[0].length > a[0].length ? p : a));
  return biggest[0] as [number, number][];
}
