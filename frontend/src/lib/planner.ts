// Tree budget planner: given N saplings, which cells should get them so that the most residents get cooler
// surfaces? Pure functions; no new modelling.
//
// Two resolutions: 300 m blocks (grid.geojson, the priority grid) or the 90 m cells the ML model itself works on
// (grid90.json). Cooling per cell comes from the pipeline's canopy scenarios (+5 / +10 / +20 percentage points of
// tree canopy, model-implied change of late-morning LST), interpolated linearly in between. Trees per canopy point
// come from whatif.json (the pipeline's own tree count for its city scenario), so the planner and the What-if
// panels agree. Land surface temperature is measured at ~100 m, so 90 m is the finest honest scale.
//
// Allocation: greedy with look-ahead. For every cell it finds the canopy level (in 1-point steps up to the cell's
// cap) with the most (residents x degrees) per tree from where the cell stands, and always buys the best such
// chunk in the city. Looking ahead matters because the model's per-cell curves are not all concave: some cells
// barely cool for the first point but do when filled, and a one-step greedy would never start on them. When the
// trees outnumber the room, the planner therefore ends at least as well as filling every cell. It is still a
// heuristic, not a proven optimum, and it is compared against two naive plans with the same budget.
import { useSyncExternalStore } from "react";
import type { Bundle } from "./data";
import { groupOf, siteSummary, type Site, type SiteGroup } from "./sites";

/** Share of a cell's open ground (not building, road or existing canopy) assumed plantable. */
export const PLANTABLE_SHARE = 0.5;
/** Largest canopy increase the scenarios cover, percentage points. */
export const MAX_PP = 20;
/** A resident "is cooled" when the cell's modelled surface cooling reaches this. */
export const COOLED_THRESHOLD_C = 1;
/** "Water nearby" for irrigation: a canal, river, stream or ariq within this distance of the cell. */
export const WATER_NEAR_M = 150;

export type Resolution = 300 | 90;
export type Strategy = "planner" | "hottest" | "even";
export const STRATEGY_NAMES: Record<Strategy, string> = { planner: "Planner", hottest: "Hottest places first", even: "Spread evenly" };

/** One candidate cell, whatever the resolution. */
export type PCell = {
  id: string; district: string; lon: number; lat: number; ring: [number, number][];
  population: number; canopy: number; building: number; road: number; anomaly: number; lst: number;
  wi5: number | null; wi10: number | null; wi20: number | null; water_m: number | null; action: string;
  /** id of the 300 m cell that contains it (itself at 300 m) */
  parent: string;
};
export type CellSet = { res: Resolution; cells: PCell[]; tpp: number };

export type PlanCell = {
  id: string; district: string; lon: number; lat: number; ring: [number, number][];
  pp: number; trees: number; coolingC: number; population: number; canopy: number; capPp: number; lst: number;
  water_m: number | null; action: string; order: number; parent: string;
};
export type PlanResult = {
  strategy: Strategy; budget: number; treesUsed: number;
  capacity: number;                // trees the eligible cells can take in all (plantable cap)
  cells: PlanCell[];               // in the order the planner chose them (first = best value)
  personDegrees: number;           // sum of residents x modelled cooling
  peopleCooled: number;            // residents of cells cooled by >= COOLED_THRESHOLD_C
  peopleReached: number;           // residents of planted cells
};

// ------------------------------------------------------------------ cells
/** Trees per percentage point of canopy in one 300 m cell, from the pipeline's city scenario. */
export function treesPerPp300(b: Bundle): number {
  const s = b.whatif.city.find((x) => x.canopy_pp > 0 && x.trees > 0) as (Bundle["whatif"]["city"][number] & { realised_canopy_gain_pp?: number }) | undefined;
  const n = b.grid.features.length;
  if (!s || !n) return 17.7;
  return s.trees / ((s.realised_canopy_gain_pp ?? s.canopy_pp) * n);
}

let c300: { b: Bundle; set: CellSet } | null = null;
function cells300(b: Bundle): CellSet {
  if (c300?.b === b) return c300.set;
  const cells = b.grid.features.map((f): PCell => {
    const c = f.properties;
    const ring = f.geometry.coordinates[0] as [number, number][];
    return {
      id: c.id, district: c.district, lon: (ring[0][0] + ring[2][0]) / 2, lat: (ring[0][1] + ring[2][1]) / 2, ring,
      population: c.population, canopy: c.canopy ?? 0, building: c.building_density ?? 0, road: c.road_share ?? 0,
      anomaly: c.anomaly_urban ?? -99, lst: c.lst_core_mean, wi5: c.wi5, wi10: c.wi10, wi20: c.wi20, water_m: c.water_m ?? null, action: c.action_text,
      parent: c.id,
    };
  });
  c300 = { b, set: { res: 300, cells, tpp: treesPerPp300(b) } };
  return c300.set;
}

type Grid90 = {
  cell_m: number; n: number; districts: string[]; row: number[]; col: number[]; lon: number[]; lat: number[]; district: number[];
  population: number[]; canopy: number[]; building: number[]; road: number[]; anomaly: number[]; lst: number[];
  wi5: number[]; wi10: number[]; wi20: number[]; water_m: number[];
};
let g90: Promise<CellSet | null> | null = null;
function cells90(b: Bundle): Promise<CellSet | null> {
  g90 ??= fetch("/data/grid90.json").then((r) => (r.ok ? r.json() : null)).then((g: Grid90 | null): CellSet | null => {
    if (!g) return null;
    const cells: PCell[] = new Array(g.n);
    const h = g.cell_m / 2, dLat = h / 111_320;
    for (let i = 0; i < g.n; i++) {
      const lon = g.lon[i], lat = g.lat[i], dLon = h / (111_320 * Math.cos((lat * Math.PI) / 180));
      cells[i] = {
        id: `n${String(g.row[i]).padStart(3, "0")}_${String(g.col[i]).padStart(3, "0")}`, district: g.districts[g.district[i]], lon, lat,
        ring: [[lon - dLon, lat + dLat], [lon + dLon, lat + dLat], [lon + dLon, lat - dLat], [lon - dLon, lat - dLat], [lon - dLon, lat + dLat]],
        population: g.population[i], canopy: g.canopy[i], building: g.building[i], road: g.road[i], anomaly: g.anomaly[i], lst: g.lst[i],
        wi5: g.wi5[i], wi10: g.wi10[i], wi20: g.wi20[i], water_m: g.water_m[i] < 0 ? null : g.water_m[i], action: "",
        // both lattices start at the top-left of the 30 m grid: a 90 m cell is 3 pixels, a 300 m cell 10
        parent: `c${String(Math.floor((3 * g.row[i] + 1.5) / 10)).padStart(3, "0")}_${String(Math.floor((3 * g.col[i] + 1.5) / 10)).padStart(3, "0")}`,
      };
    }
    // a 90 m cell is 1/9 of a 300 m block, so one canopy point needs 1/9 of the trees
    return { res: 90, cells, tpp: treesPerPp300(b) * (g.cell_m / 300) ** 2 };
  }).catch(() => null);
  return g90;
}

/** The candidate cells at a resolution (90 m loads lazily, about 4 MB). Null if grid90.json is missing. */
export function loadCells(b: Bundle, res: Resolution): Promise<CellSet | null> {
  return res === 300 ? Promise.resolve(cells300(b)) : cells90(b);
}

/** Canopy points that fit in a cell: half of its open ground, at most MAX_PP. */
export function capPp(c: PCell): number {
  return Math.max(0, Math.min(MAX_PP, 100 * PLANTABLE_SHARE * (1 - c.building - c.road - c.canopy)));
}

/** Modelled surface cooling (deg C, positive = cooler) for `pp` added canopy points. */
export function coolingAt(c: PCell, pp: number): number {
  if (pp <= 0 || c.wi5 == null || c.wi10 == null || c.wi20 == null) return 0;
  const xs = [0, 5, 10, 20], ys = [0, -c.wi5, -c.wi10, -c.wi20];
  for (let i = 1; i < xs.length; i++) if (pp <= xs[i]) return ys[i - 1] + ((ys[i] - ys[i - 1]) * (pp - xs[i - 1])) / (xs[i] - xs[i - 1]);
  return ys[3];
}

// ------------------------------------------------------------------ plans
/** Where to plant: a district (or the whole city), and optionally only cells with water nearby. */
export type Scope = { district: string | null; waterOnly: boolean };
type Cand = { c: PCell; cap: number };

function candidates(set: CellSet, scope: Scope): Cand[] {
  const out: Cand[] = [];
  for (const c of set.cells) {
    if (scope.district && c.district !== scope.district) continue;
    if (scope.waterOnly && (c.water_m == null || c.water_m > WATER_NEAR_M)) continue;
    const cap = capPp(c);
    if (cap <= 0 || c.wi5 == null) continue;
    out.push({ c, cap });
  }
  return out;
}

/** Trees all eligible cells can take together. */
export function capacityTrees(set: CellSet, scope: Scope): number {
  return Math.round(candidates(set, scope).reduce((s, k) => s + k.cap, 0) * set.tpp);
}

function finish(strategy: Strategy, budget: number, tpp: number, picks: { k: Cand; pp: number }[], capacity: number): PlanResult {
  const cells: PlanCell[] = picks.filter((x) => x.pp > 1e-9).map(({ k, pp }, i) => ({
    id: k.c.id, district: k.c.district, lon: k.c.lon, lat: k.c.lat, ring: k.c.ring, pp, trees: Math.round(pp * tpp),
    coolingC: coolingAt(k.c, pp), population: k.c.population, canopy: k.c.canopy, capPp: k.cap, lst: k.c.lst,
    water_m: k.c.water_m, action: k.c.action, order: i + 1, parent: k.c.parent,
  }));
  return {
    strategy, budget, cells, capacity,
    treesUsed: Math.round(cells.reduce((s, x) => s + x.pp, 0) * tpp),
    personDegrees: cells.reduce((s, x) => s + x.population * x.coolingC, 0),
    peopleCooled: cells.reduce((s, x) => s + (x.coolingC >= COOLED_THRESHOLD_C ? x.population : 0), 0),
    peopleReached: cells.reduce((s, x) => s + x.population, 0),
  };
}

/** Binary max-heap keyed on `v`. */
class Heap<T extends { v: number }> {
  private a: T[] = [];
  get size() { return this.a.length; }
  push(x: T) { const a = this.a; a.push(x); let i = a.length - 1; while (i > 0) { const p = (i - 1) >> 1; if (a[p].v >= a[i].v) break; [a[p], a[i]] = [a[i], a[p]]; i = p; } }
  pop(): T | undefined {
    const a = this.a; if (!a.length) return undefined;
    const top = a[0], last = a.pop()!;
    if (a.length) {
      a[0] = last; let i = 0;
      for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < a.length && a[l].v > a[m].v) m = l; if (r < a.length && a[r].v > a[m].v) m = r; if (m === i) break; [a[m], a[i]] = [a[i], a[m]]; i = m; }
    }
    return top;
  }
}

/** The planner: most residents x degrees per tree, looking ahead to the best canopy level of each cell. */
/**
 * Gain-per-tree greedy from a starting allocation `pp0`: repeatedly adds the canopy chunk with the most
 * resident-degrees of cooling per tree. Chunks are whole steps of the modelled curve, so a cell whose cooling only
 * starts to pay at 5 or 10 points is not passed over (look-ahead); a chunk too big for what is left is re-planned
 * within reach.
 */
function greedyFrom(cand: Cand[], tpp: number, pp0: Float64Array, order0: number[], budget: number) {
  const pp = Float64Array.from(pp0);
  const first = new Int32Array(cand.length).fill(-1);
  const order = order0.slice();
  order.forEach((i, n) => { first[i] = n; });
  const heap = new Heap<{ v: number; i: number; d: number }>();
  let left = budget - pp.reduce((s, x) => s + x, 0) * tpp;
  const push = (i: number, maxD = Infinity) => {
    const k = cand[i], from = pp[i], top = Math.min(k.cap, from + maxD);
    if (top - from <= 1e-9 || k.c.population <= 0) return;
    const base = coolingAt(k.c, from);
    let best = 0, bestD = 0;
    for (let lvl = Math.floor(from) + 1; ; lvl++) {
      const to = Math.min(lvl, top), d = to - from;
      const v = (k.c.population * (coolingAt(k.c, to) - base)) / (d * tpp);
      if (v > best + 1e-12) { best = v; bestD = d; }
      if (to >= top) break;
    }
    if (best > 0) heap.push({ v: best, i, d: bestD });
  };
  cand.forEach((_, i) => push(i));
  while (heap.size && left / tpp > 0.05) {
    const s = heap.pop()!;
    const cost = s.d * tpp;
    if (cost > left + 1e-9) { push(s.i, left / tpp); continue; }
    if (first[s.i] < 0) { first[s.i] = order.length; order.push(s.i); }
    pp[s.i] += s.d; left -= cost;
    push(s.i);
  }
  return order.map((i) => ({ k: cand[i], pp: pp[i] }));
}

/** Smallest canopy gain (points) that cools cell `c` by COOLED_THRESHOLD_C, or Infinity within its cap. */
function ppToCool(c: PCell, cap: number): number {
  if (coolingAt(c, cap) < COOLED_THRESHOLD_C) return Infinity;
  let lo = 0, hi = cap;
  for (let it = 0; it < 30; it++) { const m = (lo + hi) / 2; if (coolingAt(c, m) >= COOLED_THRESHOLD_C) hi = m; else lo = m; }
  return hi;
}

/**
 * The planner. It optimises the number it headlines, residents cooled by at least COOLED_THRESHOLD_C:
 * (a) cells are first brought to that threshold, the most residents per tree first (cells that cannot reach it are
 * skipped), then any trees left go where they add the most resident-degrees; (b) the plain resident-degree greedy.
 * It keeps whichever cools more residents by the threshold, and on a tie the one with more resident-degrees.
 */
export function planGreedy(set: CellSet, budget: number, scope: Scope): PlanResult {
  const tpp = set.tpp, cand = candidates(set, scope), cap = capacityTrees(set, scope);
  const none = new Float64Array(cand.length);
  const degrees = finish("planner", budget, tpp, greedyFrom(cand, tpp, none, [], budget), cap);

  const need = cand.map((k, i) => ({ i, pp: ppToCool(k.c, k.cap), pop: k.c.population }))
    .filter((x) => Number.isFinite(x.pp) && x.pop > 0)
    .sort((a, b) => b.pop / b.pp - a.pop / a.pp);
  const pp0 = new Float64Array(cand.length), order0: number[] = [];
  let left = budget;
  for (const x of need) {
    const cost = x.pp * tpp;
    if (cost > left) continue;
    pp0[x.i] = x.pp; order0.push(x.i); left -= cost;
    if (left / tpp < 0.05) break;
  }
  const reach = finish("planner", budget, tpp, greedyFrom(cand, tpp, pp0, order0, budget), cap);

  const better = reach.peopleCooled > degrees.peopleCooled * 1.005 ||
    (reach.peopleCooled >= degrees.peopleCooled * 0.995 && reach.personDegrees > degrees.personDegrees);
  return better ? reach : degrees;
}

/** Naive plan 1: fill the hottest cells (anomaly against the city median) to their plantable cap. */
export function planHottest(set: CellSet, budget: number, scope: Scope): PlanResult {
  const tpp = set.tpp;
  const cand = candidates(set, scope).sort((x, y) => y.c.anomaly - x.c.anomaly);
  const picks: { k: Cand; pp: number }[] = [];
  let left = budget;
  for (const k of cand) {
    if (left <= 0) break;
    const pp = Math.min(k.cap, left / tpp);
    picks.push({ k, pp }); left -= pp * tpp;
  }
  return finish("hottest", budget, tpp, picks, capacityTrees(set, scope));
}

/** Naive plan 2: the same number of canopy points in every cell (up to its cap). */
export function planEven(set: CellSet, budget: number, scope: Scope): PlanResult {
  const tpp = set.tpp, cand = candidates(set, scope);
  let lo = 0, hi = MAX_PP;
  const cost = (lvl: number) => cand.reduce((s, k) => s + Math.min(k.cap, lvl), 0) * tpp;
  for (let it = 0; it < 40; it++) { const mid = (lo + hi) / 2; if (cost(mid) > budget) hi = mid; else lo = mid; }
  return finish("even", budget, tpp, cand.map((k) => ({ k, pp: Math.min(k.cap, lo) })), capacityTrees(set, scope));
}

export function planAll(set: CellSet, budget: number, scope: Scope): Record<Strategy, PlanResult> {
  return { planner: planGreedy(set, budget, scope), hottest: planHottest(set, budget, scope), even: planEven(set, budget, scope) };
}

// ------------------------------------------------------------------ sites in a plan
/** Number of sites of each group in the planted cells whose modelled cooling reaches `minCooling`. */
export function siteCounts(r: PlanResult, byCell: Map<string, Site[]>, minCooling = COOLED_THRESHOLD_C): Record<SiteGroup, number> {
  const out = { children: 0, health: 0, play: 0 };
  for (const c of r.cells) if (c.coolingC >= minCooling) for (const s of byCell.get(c.id) ?? []) {
    const g = groupOf(s.kind);
    if (g) out[g]++;
  }
  return out;
}

/** Sites inside the planted cells (for the map), at most `max`. */
export function sitesInPlan(r: PlanResult, byCell: Map<string, Site[]>, max = 400): Site[] {
  const out: Site[] = [];
  for (const c of r.cells) for (const s of byCell.get(c.id) ?? []) { if (out.length >= max) return out; if (groupOf(s.kind)) out.push(s); }
  return out;
}

// ------------------------------------------------------------------ export
/** CSV of a plan, one row per cell, in the planner's order. */
export function planCsv(r: PlanResult, res: Resolution, district: string | null, sites?: Map<string, Site[]>): string {
  const head = ["order", "cell_id", "cell_m", "district", "lon", "lat", "trees", "canopy_added_pp", "canopy_now_pct", "plantable_cap_pp",
    "modelled_lst_change_c", "residents", "summer_lst_c", "nearest_water_m", "recommended_measure", "sites_in_cell"];
  const q = (s: string) => (/[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);
  const rows = r.cells.map((c) => [c.order, c.id, res, c.district, c.lon.toFixed(5), c.lat.toFixed(5), c.trees, c.pp.toFixed(1), (c.canopy * 100).toFixed(1),
    c.capPp.toFixed(1), (-c.coolingC).toFixed(2), Math.round(c.population), c.lst.toFixed(1), c.water_m ?? "", q(c.action ?? ""), q(siteSummary(sites?.get(c.id), 9))].join(","));
  const note = `# Tashkent Heat Atlas planting list: ${r.treesUsed} trees, ${district ?? "whole city"}, ${res} m cells. Cooling is a model-implied association for late-morning land surface temperature (Landsat, ~11:04), an upper bound, not a forecast. nearest_water_m: distance to the nearest canal, river, stream or ariq in OpenStreetMap.`;
  return [note, head.join(","), ...rows].join("\n");
}

export function downloadText(name: string, text: string, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ------------------------------------------------------------------ shared with the map
// The Plant trees panel publishes the plan; the map outlines its cells (with a tooltip on hover), shows the
// facilities inside them and the 30 m plantable-ground layer underneath.
export type PlanHover = {
  id: string; district: string; trees: number; coolingC: number; population: number; water_m: number | null; sites: string; order: number; res: Resolution;
  parent: string; lst: number;  // 300 m cell that contains it; core-summer mean LST of the cell itself
};
type Ring = GeoJSON.FeatureCollection<GeoJSON.Polygon>;
export type ActivePlan = {
  res: Resolution;
  cells: GeoJSON.FeatureCollection<GeoJSON.Polygon, PlanHover>;
  compare: Ring | null;
  focus: string | null;
  /** show the planned cells as they would be after planting (modelled surface temperature) */
  after: boolean;
} | null;
let current: ActivePlan = null;
const listeners = new Set<() => void>();
export function setActivePlan(v: ActivePlan) { current = v; listeners.forEach((f) => f()); }
const subscribe = (f: () => void) => { listeners.add(f); return () => { listeners.delete(f); }; };
export const useActivePlan = () => useSyncExternalStore(subscribe, () => current);

/** GeoJSON of planned cells for the map. */
export function planFeatures(r: PlanResult, res: Resolution, sites: Map<string, Site[]>): NonNullable<ActivePlan>["cells"] {
  return {
    type: "FeatureCollection",
    features: r.cells.map((c) => ({
      type: "Feature" as const, geometry: { type: "Polygon" as const, coordinates: [c.ring] },
      properties: { id: c.id, district: c.district, trees: c.trees, coolingC: c.coolingC, population: Math.round(c.population), water_m: c.water_m, sites: siteSummary(sites.get(c.id), 3), order: c.order, res, parent: c.parent, lst: c.lst },
    })),
  };
}
export const ringFeatures = (r: PlanResult): Ring => ({
  type: "FeatureCollection",
  features: r.cells.map((c) => ({ type: "Feature" as const, geometry: { type: "Polygon" as const, coordinates: [c.ring] }, properties: { id: c.id } })),
});
