// Which variant of the Night and Street-level layers is shown. Chosen in the legend, read by the map.
import { useSyncExternalStore } from "react";
import type { Meta, WebLayer } from "./data";

export type NightView = "night" | "day_night";
export type StreetView = "street_heat" | "street_shade";
type State = { night: NightView; street: StreetView };

let state: State = { night: "night", street: "street_heat" };
const subs = new Set<() => void>();
export function setWebView(p: Partial<State>) { state = { ...state, ...p }; subs.forEach((f) => f()); }
export function useWebView(): State {
  return useSyncExternalStore((f) => { subs.add(f); return () => subs.delete(f); }, () => state);
}

/** The overlay drawn for a mode, with its URL resolved (bridge files live under /data, ML files under /ml-web). */
export function webLayerFor(meta: Meta, mode: string, v: State): { key: string; layer: WebLayer; url: string } | null {
  const key = mode === "night" ? v.night : mode === "street" ? v.street : null;
  const layer = key ? meta.web_layers?.[key] : undefined;
  if (!key || !layer) return null;
  return { key, layer, url: layer.file.startsWith("/") ? layer.file : `/data/${layer.file}` };
}
