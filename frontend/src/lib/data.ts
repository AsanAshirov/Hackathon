// Data layer. Every call tries the FastAPI backend first (/api/*) and falls back to the
// static files in /data/*, so the dashboard keeps working if the backend is down on demo day.
import type { FeatureCollection, Feature, Polygon, MultiPolygon, Point } from "geojson";

export type Scene = { date: string; scene_id: string; role: "core" | "multi-year" | "holdout"; png: string; rgb?: string; city_median_c: number; city_p90_c: number; clear_fraction: number; green_reference_c?: number };

export type Meta = {
  synthetic: boolean; title: string; city: string;
  bounds: [number, number, number, number];
  raster_bounds: [[number, number], [number, number], [number, number], [number, number]];
  pixel_m: number; grid_cell_m: number; overlays?: { plantable?: string };
  /** layers served from ml/outputs/web (/ml-web): MODIS 1 km and the modelled 10 m street level */
  web_layers?: Partial<Record<"street_heat" | "street_shade" | "night" | "evening" | "afternoon" | "day_night", WebLayer>>;
  street_tiles?: { tiles: string[]; minzoom: number; maxzoom: number };
  street_level?: { wording: string; limitations: string[]; buildings: number; height_source_share: Record<string, number>; streets_km: number; hot_and_unshaded_km: number };
  night_overpass?: string | null;
  /** research steps 15-21 (ml/outputs/tables), when they have run */
  research?: {
    parks?: { n: number; area_ha: number; resolved: number; cool: number; median_cooling_c: number; median_reach_m: number;
              refuge_classes: Record<string, number>; sites_within_800m: number; median_site_distance_m: number;
              by_canopy: { band: string; parks: number; share_cool: number | null; median_contrast_c: number | null }[] };
    green_norm?: { m2: [number, number]; floor_m2: number; code: string; source: string; verify: string; city: Record<string, number>; city_access: DistrictGreen };
    metal_roofs?: { published_km2: number; scenario_km2: [number, number]; kept: [number, number]; district_rank_rho: number };
    cool_surfaces?: { scope: string; lever: string; treated_ha: number | null; treated_pct: number | null; energy_c: number | null; model_c: number | null }[];
    benchmarks?: { what: string; ours: number; published: number; unit: string; source: string }[];
    utfvi?: { strongest_share: number; strongest_in_hotspots: number; stronger_in_hotspots: number };
  }; lst_domain_c: [number, number]; overpass_local_time: string; variable: string;
  scenes: Scene[]; core_dates: string[]; build_dates: string[]; build_period: string; holdout_date: string; holdout_dates: string[];
  city_stats: { area_km2: number; lst_median_c: number; lst_p90_c: number; green_reference_c: number; hotspot_area_km2: number; hotspot_share: number; hotspot_patches: number; population: number; population_in_hotspots: number };
  hotspot_rule: { anomaly: string; score: string; hot: string; zone: string; grades: Record<string, string> };
  priority_formula: string; caveat: string; limitations: string[]; attribution: string[];
};

export type Action = "act_first" | "survey_non_green" | "monitor" | "low";
export type WebLayer = { file: string; title: string; unit: string | null; type: string; legend: { value: number; color: string; label?: string }[]; note: string | null; resolution_m: number | null };
export type CellProps = {
  id: string; district: string; lst: Record<string, number>; lst_core_mean: number; anomaly_urban: number; anomaly_green: number;
  z_core: number; hot_freq: number; persistence: "persistent" | "frequent" | "occasional" | "none";
  hotspot_share: number; ndvi: number; ndbi: number; building_density: number; canopy: number; park_dist_m: number; surface: string; population: number;
  hazard: number; exposure: number; vulnerability: number; priority: number; priority_rank: number; robust: boolean;
  action: Action; action_key: string; action_label: string; action_text: string;
  /** model-implied change of LST (deg C) for +5 / +10 / +20 percentage points of tree canopy */
  wi5: number | null; wi10: number | null; wi20: number | null;
  /** metres to the nearest canal, river, stream or ariq (OSM); absent in older builds */
  road_share?: number; water_m?: number | null;
  /** MODIS night (~03:00) anomaly of the 1 km pixel the cell lies in; information only */
  night_anomaly?: number | null;
};
export type DistrictProps = {
  name: string; area_km2: number; lst_mean: number; lst_median: number; lst_p90: number; anomaly_urban: number; anomaly_green: number;
  hotspot_area_km2: number; hotspot_share: number; ndvi_mean: number; ndbi_mean: number; population: number; priority_mean: number;
  act_first_cells: number; rank_lst: number; by_date: Record<string, { median: number; p90: number }>;
  /** research steps 17, 20, 21: public green m2 per resident, gap to the 17 m2 norm, shares of residents within reach */
  green?: DistrictGreen;
};
export type DistrictGreen = {
  green_m2?: number; green_broad_m2?: number; gap_ha?: number; near_green?: number; near_cooling_park?: number; walk_refuge?: number;
  rule3?: number; rule30?: number; rule300?: number; rule_all?: number; under5?: number; over65?: number;
};
export type HotspotProps = {
  id: string; rank: number; area_km2: number; lst_core_mean: number; anomaly_urban: number; anomaly_green: number; surface: string; districts: string[]; persistence: string;
  heat_load: number; population: number; ndvi: number; priority: number; status: "ACT FIRST" | "REQUIRES SURVEY" | "MONITOR"; action_text: string | null; lon: number; lat: number;
  /** research step 16: modelled surface cooling (deg C, negative = cooler) of each lever, and the largest one */
  levers?: { trees_c: number | null; roofs_c: number | null; paving_c: number | null; roof_share: number | null; first: string };
};
export type Factor = { name: string; group: string; spearman_rho: number; coef_per_sd_c: number | null; importance_share: number; curve: { x: number; y: number }[] };
export type Drivers = { source: string; unit: string; n: number; target: string; model: { name: string; r2_cv: number; r2_random: number; r2_leave_one_district_out: number; rmse_c: number; cv: string }; groups: { name: string; share: number }[]; factors: Factor[]; scatter: { ndvi: number; ndbi: number; lst: number }[]; wording: string };
export type WhatIfPoint = { canopy_pp: number; lst_delta_c: number; lo: number; hi: number; trees: number };
/** Tree-canopy scenarios of the ML pipeline: steps are percentage points of added canopy (0, 5, 10, 20). */
export type WhatIf = { source: string; lever: string; steps: number[]; label: string; districts: Record<string, WhatIfPoint[]>; city: WhatIfPoint[]; hotspots: WhatIfPoint[] };
export type Validation = {
  source: string;
  pairwise_jaccard: { a: string; b: string; jaccard: number }[]; chance_jaccard: number;
  district_rank_spearman: { a: string; b: string; rho: number }[];
  holdouts: { date: string; scene: string; persistent_hot_on_holdout: number; holdout_hot_inside_persistent: number; lift: number }[];
  reference_zones: { name: string; expected: "expected_hot" | "expected_cool"; lon: number; lat: number; anomaly_urban: number | null; pass: boolean | null; dates_as_expected?: string }[];
  checks: { name: string; detail: string; status: string }[];
};
export type Health = { ok: boolean; synthetic: boolean; model: { kind: string; name?: string; [k: string]: unknown } };
export type Prediction = { n_cells: number; lst_base_c: number; lst_delta_c: number; lst_new_c: number; interval_c: [number, number] | null; trees: number | null; label: string; model: { kind: string; name?: string } };

export type Bundle = {
  meta: Meta;
  districts: FeatureCollection<Polygon | MultiPolygon, DistrictProps>;
  grid: FeatureCollection<Polygon, CellProps>;
  hotspots: FeatureCollection<Polygon | MultiPolygon, HotspotProps>;
  drivers: Drivers; whatif: WhatIf; validation: Validation;
  reference_zones: FeatureCollection<Point, { name: string; expected: string }>;
  backend: boolean;
};

const STATIC: Record<string, string> = {
  meta: "meta.json", districts: "districts.geojson", grid: "grid.geojson", hotspots: "hotspots.geojson",
  drivers: "drivers.json", whatif: "whatif.json", validation: "validation.json", reference_zones: "reference_zones.geojson",
};

async function getJSON<T>(url: string, timeoutMs = 4000): Promise<T> {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(url, { signal: ctl.signal });
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    return (await r.json()) as T;
  } finally { clearTimeout(t); }
}

export async function loadBundle(): Promise<Bundle> {
  let backend = true;
  try { await getJSON<Health>("/api/health", 1500); } catch { backend = false; }
  const entries = await Promise.all(Object.entries(STATIC).map(async ([name, file]) => {
    if (backend) { try { return [name, await getJSON(`/api/${name}`, 15000)] as const; } catch { /* fall through */ } }
    return [name, await getJSON(`/data/${file}`, 15000)] as const;
  }));
  const bundle = { ...(Object.fromEntries(entries) as Omit<Bundle, "backend">), backend };
  // flatten per-date LST so MapLibre expressions can read it (nested objects are stringified in vector tiles)
  for (const f of bundle.grid.features) {
    const p = f.properties as CellProps & Record<string, number>;
    for (const [d, v] of Object.entries(p.lst)) if (Number.isFinite(v)) p[`t_${d}`] = v;
  }
  return bundle;
}

export type PixelStats = { area_km2: number | null; dates: Record<string, { n: number; mean: number; median: number; p10: number; p90: number; hist: number[] }> };

/** 30 m pixel statistics for a drawn polygon (backend only; null when the API is offline). */
export async function areaPixels(b: Bundle, ring: [number, number][]): Promise<PixelStats | null> {
  if (!b.backend) return null;
  try {
    const r = await fetch("/api/area", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ ring }) });
    return r.ok ? ((await r.json()) as PixelStats) : null;
  } catch { return null; }
}

/** Linear interpolation of a scenario curve (values at `steps`) at x. */
export function interp(steps: number[], values: number[], x: number) {
  const j = steps.findIndex((s) => s >= x);
  const i = j < 0 ? steps.length - 1 : Math.max(1, j);
  const t = (x - steps[i - 1]) / (steps[i] - steps[i - 1]);
  return values[i - 1] + (values[i] - values[i - 1]) * Math.min(1, Math.max(0, t));
}

/** Largest canopy increase the scenarios cover (percentage points). */
export const maxCanopyPp = (b: Bundle) => b.whatif.steps[b.whatif.steps.length - 1];

export async function predictCells(b: Bundle, cellIds: string[], canopyPp: number): Promise<Prediction | null> {
  if (!b.backend || !cellIds.length) return null;
  try {
    const r = await fetch("/api/predict", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ cell_ids: cellIds, canopy_pp: canopyPp }) });
    return r.ok ? ((await r.json()) as Prediction) : null;
  } catch { return null; }
}

export const rasterUrl = (date: string) => `/data/rasters/lst_${date}.png`;

export async function getHealth(): Promise<Health | null> {
  try { return await getJSON<Health>("/api/health", 1500); } catch { return null; }
}

/** What-if: ask the backend; if it is down, interpolate the district's scenario curve from whatif.json. */
export async function predictDistrict(b: Bundle, district: string, canopyPp: number): Promise<Prediction> {
  if (b.backend) {
    try {
      const r = await fetch("/api/predict", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ district, canopy_pp: canopyPp }) });
      if (r.ok) return (await r.json()) as Prediction;
    } catch { /* fall back */ }
  }
  const curve = b.whatif.districts[district] ?? [];
  const d = b.districts.features.find((f) => f.properties.name === district)!.properties;
  const at = (k: "lst_delta_c" | "lo" | "hi" | "trees") => (curve.length ? interp(curve.map((p) => p.canopy_pp), curve.map((p) => p[k]), canopyPp) : 0);
  const delta = at("lst_delta_c");
  return { n_cells: 0, lst_base_c: d.lst_mean, lst_delta_c: delta, lst_new_c: d.lst_mean + delta, interval_c: [at("lo"), at("hi")], trees: Math.round(at("trees") / 100) * 100, label: b.whatif.label, model: { kind: "precomputed", name: b.drivers.model.name } };
}

export type { Feature };
