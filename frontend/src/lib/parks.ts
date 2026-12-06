// Park cooling cards (data/parks.geojson, from ML step 20): every green space of at least 0.5 ha with whether it
// measurably cools the streets around it, how much tree canopy and midday shade it has, and what to do there.
// Loaded lazily; the Parks and Heatwave tasks publish what the map should draw.
import { useSyncExternalStore } from "react";

export type ParkProps = {
  id: string; name: string | null; kind: "park" | "woodland" | "cemetery" | string; district: string;
  card: string; action: string; area_ha: number; canopy: number; shade13: number; refuge: string;
  resolved: boolean; cools: boolean; contrast_c: number | null; cooling_c: number | null; reach_m: number | null;
  falling: boolean; residents_300m: number; lon: number; lat: number;
};
export type Parks = GeoJSON.FeatureCollection<GeoJSON.Polygon | GeoJSON.MultiPolygon, ParkProps>;

/** What the card says, in three map colours. */
export type ParkStatus = "cools" | "warm" | "unknown";
export const parkStatus = (p: ParkProps): ParkStatus => (!p.resolved ? "unknown" : p.cools ? "cools" : "warm");
// not red: the parks sit on the heat colours, so "does not cool" must not read as "hot"
export const PARK_COLORS: Record<ParkStatus, string> = { cools: "#2f8f4e", warm: "#7c3aed", unknown: "#a1a1aa" };
export const REFUGE_COLOR = "#0369a1";
export const parkName = (p: ParkProps) => p.name ?? `Unnamed ${p.kind === "woodland" ? "wood" : p.kind}`;
export const isRefuge = (p: ParkProps) => p.refuge === "shaded refuge";

let all: Promise<Parks | null> | null = null;
export function loadParks(): Promise<Parks | null> {
  all ??= fetch("/data/parks.geojson").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  return all;
}

// ------------------------------------------------------------------ shared with the map
// colorBy "card": green cools / red no measurable cooling / grey too narrow to measure; "refuge": shaded parks only.
export type ActiveParks = { parks: Parks; colorBy: "card" | "refuge"; focus: string | null } | null;
let active: ActiveParks = null;
const subs = new Set<() => void>();
export function setActiveParks(a: ActiveParks) { active = a; subs.forEach((f) => f()); }
export function useActiveParks(): ActiveParks {
  return useSyncExternalStore((f) => { subs.add(f); return () => subs.delete(f); }, () => active);
}
