// Schools, kindergartens, clinics, playgrounds and care homes with the heat of their 100 m surroundings
// (data/sites.geojson, written by pipeline/build_dashboard_data.py from ml/outputs/vectors/sensitive_sites.geojson).
// Loaded lazily: only the Plant trees and Heatwave tasks need it.
import { useSyncExternalStore } from "react";

export type Site = {
  id: string; kind: string; name: string | null; district: string; cell: string | null; cell90?: string | null;
  anomaly_c: number | null; hot_freq: number | null; canopy: number | null; rank_in_kind: number; lon: number; lat: number;
  /** nearest shaded park (at least half its ground in shade at 13:00), research step 20 */
  refuge?: { park: string | null; name: string | null; m: number };
};

export const SITE_GROUPS = [
  { id: "children", label: "Schools and kindergartens", short: "schools, kindergartens", kinds: ["school", "kindergarten"] },
  { id: "health", label: "Clinics, hospitals and care homes", short: "clinics, hospitals", kinds: ["hospital", "clinic", "nursing_home", "social_facility"] },
  { id: "play", label: "Playgrounds", short: "playgrounds", kinds: ["playground"] },
] as const;
export type SiteGroup = (typeof SITE_GROUPS)[number]["id"];
export const groupOf = (kind: string): SiteGroup | null => SITE_GROUPS.find((g) => (g.kinds as readonly string[]).includes(kind))?.id ?? null;

export const SITE_NAMES: Record<string, [string, string]> = {
  school: ["school", "schools"], kindergarten: ["kindergarten", "kindergartens"], hospital: ["hospital", "hospitals"], clinic: ["clinic", "clinics"],
  playground: ["playground", "playgrounds"], college: ["college", "colleges"], university: ["university", "universities"],
  nursing_home: ["care home", "care homes"], social_facility: ["social facility", "social facilities"],
};
export const kindName = (k: string, n = 1) => (SITE_NAMES[k] ?? [k, k])[n === 1 ? 0 : 1];

let all: Promise<Site[]> | null = null;
/** Every site; an empty list if the file is missing (data/ built before sites were added). */
export function loadSites(): Promise<Site[]> {
  all ??= fetch("/data/sites.geojson")
    .then((r) => (r.ok ? r.json() : { features: [] }))
    .then((fc: { features: { properties: Omit<Site, "lon" | "lat">; geometry: { coordinates: [number, number] } }[] }) =>
      fc.features.map((f) => ({ ...f.properties, lon: f.geometry.coordinates[0], lat: f.geometry.coordinates[1] })))
    .catch(() => []);
  return all;
}

/** Sites grouped by the id of their 300 m grid cell, or of their 90 m model cell. */
export async function loadSitesByCell(res: 300 | 90 = 300): Promise<Map<string, Site[]>> {
  const m = new Map<string, Site[]>();
  for (const s of await loadSites()) {
    const id = res === 300 ? s.cell : s.cell90;
    if (!id) continue;
    const a = m.get(id); if (a) a.push(s); else m.set(id, [s]);
  }
  return m;
}

/** "2 schools, 1 clinic" */
export function siteSummary(sites: Site[] | undefined, max = 3): string {
  if (!sites?.length) return "";
  const n = new Map<string, number>();
  for (const s of sites) n.set(s.kind, (n.get(s.kind) ?? 0) + 1);
  const parts = [...n.entries()].sort((a, b) => b[1] - a[1]).map(([k, v]) => `${v} ${kindName(k, v)}`);
  return parts.slice(0, max).join(", ") + (parts.length > max ? ", …" : "");
}

// ------------------------------------------------------------------ shared with the map
// The Heatwave panel publishes the sites it lists (only those hotter than the city are drawn); the Plant panel
// publishes the sites inside its planned cells (all drawn). The map draws them as points and rings the focused one.
export type ActiveSites = { sites: Site[]; focus: string | null; all?: boolean } | null;
let current: ActiveSites = null;
const listeners = new Set<() => void>();
export function setActiveSites(v: ActiveSites) { current = v; listeners.forEach((f) => f()); }
const subscribe = (f: () => void) => { listeners.add(f); return () => { listeners.delete(f); }; };
export const useActiveSites = () => useSyncExternalStore(subscribe, () => current);
