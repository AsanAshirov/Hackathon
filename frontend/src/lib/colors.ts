// Colour system. LST uses the IPCC AR6 sequential temperature palette (IPCC-WG1/colormaps,
// temp_seq) on ONE fixed deg C domain shared by every date. Anomalies use IPCC temp_div.
// Warm hues are reserved for temperature; vegetation uses green, priority uses violet.
export const TEMP_SEQ = ["#fefecb", "#fae892", "#f1c25f", "#e99a52", "#dd744f", "#b84f47", "#7f3b34", "#482a1b", "#191900"];
export const TEMP_DIV = ["#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f8f8f7", "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f"];
// share of dates a cell was hot (0..1): cream -> dark red, same warm family as temperature
export const PERSIST_SEQ = ["#f6f1e7", "#f3dca0", "#eaa760", "#d06b4a", "#9c3f36", "#5a2620"];
// priority score 0..100: violet, so it never reads as temperature
export const PRIORITY_SEQ = ["#f7f5ff", "#e4dcff", "#c4b2fb", "#9b7cf2", "#7144d6", "#4c1d95"];
export const NDVI_SEQ = ["#f7f4ea", "#d9e8b8", "#a6d08a", "#6bb36b", "#3a8f4f", "#1d6b3a", "#0b4627"];

export const ACTION_COLORS: Record<string, string> = {
  act_first: "#6d28d9",        // top-decile priority, the recommended measure is greening
  survey_non_green: "#c026d3", // top-decile priority, another measure (cool roofs, survey, monitoring)
  monitor: "#c4b5fd",
  low: "rgba(0,0,0,0)",
};
export const ACTION_LABELS: Record<string, string> = {
  act_first: "Act first — top 10% priority, greening fits",
  survey_non_green: "Survey — top 10% priority, other measures (cool roofs, shade)",
  monitor: "Monitor — medium to high priority",
  low: "Lower priority",
};

function hexToRgb(h: string) { return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); }

export function rampColor(stops: string[], t: number) {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = hexToRgb(stops[i]), b = hexToRgb(stops[i + 1]);
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
}

export const lstColor = (v: number, [lo, hi]: [number, number]) => rampColor(TEMP_SEQ, (v - lo) / (hi - lo));

/** MapLibre "interpolate" expression for a ramp over [lo, hi]. */
export function rampExpression(stops: string[], lo: number, hi: number, get: unknown) {
  const out: unknown[] = ["interpolate", ["linear"], get];
  stops.forEach((c, i) => out.push(lo + ((hi - lo) * i) / (stops.length - 1), c));
  return out;
}

export const cssGradient = (stops: string[]) => `linear-gradient(90deg, ${stops.join(", ")})`;

export const fmt = {
  c: (v: number | null | undefined, d = 1) => (v == null || Number.isNaN(v) ? "—" : `${v.toFixed(d)} °C`),
  dc: (v: number | null | undefined, d = 1) => (v == null || Number.isNaN(v) ? "—" : `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(d)} °C`),
  pct: (v: number, d = 0) => `${(v * 100).toFixed(d)}%`,
  km2: (v: number, d = 1) => `${v.toFixed(d)} km²`,
  int: (v: number) => v.toLocaleString("en-US"),
  date: (iso: string) => new Date(iso + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }),
  dateShort: (iso: string) => new Date(iso + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" }),
};
