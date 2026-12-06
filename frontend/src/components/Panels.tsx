import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis, Line, LineChart } from "recharts";
import type { Bundle, CellProps, Feature } from "../lib/data";
import { rasterUrl } from "../lib/data";
import { ACTION_COLORS, ACTION_LABELS, TEMP_SEQ, fmt, lstColor, rampColor } from "../lib/colors";
import { Badge, Note, Section, Stat } from "./ui";

export type EvidenceTab = "overview" | "districts" | "drivers" | "priority" | "validation" | "method";
/** Rail entries: the evidence panels in this file plus the three task panels (PlannerPanel, TaskPanels). */
export type Tab = EvidenceTab | "plant" | "heatwave" | "plot" | "parks";
export const TABS: { id: Tab; label: string }[] = [
  { id: "overview", label: "Overview" }, { id: "districts", label: "Districts" }, { id: "drivers", label: "Drivers" },
  { id: "priority", label: "Priority" }, { id: "validation", label: "Validation" }, { id: "method", label: "Method" },
];

type P = { b: Bundle; date: string; selected: string | null; onSelect: (d: string) => void; onFlyTo: (lon: number, lat: number) => void };

export function Overview(p: P) {
  const { b, date } = p;
  const s = b.meta.city_stats;
  const scene = b.meta.scenes.find((x) => x.date === date)!;
  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-[22px] font-semibold leading-tight tracking-tight text-ink-900">
          {fmt.km2(s.hotspot_area_km2, 0)} of Tashkent is a <span className="text-heat-700">persistent surface hotspot</span>
        </h2>
        <Note>{fmt.pct(s.hotspot_share, 1)} of the city's land, in {s.hotspot_patches} patches, was hot (z ≥ 1) on at least 75% of {b.meta.build_dates.length} clear summer scenes from {b.meta.build_period.replace("-", "–")}. About {fmt.int(Math.round(s.population_in_hotspots / 1000) * 1000)} people live inside them.</Note>
        {b.meta.research?.metal_roofs && (() => { const m = b.meta.research.metal_roofs; return (
          <p className="mt-1.5 border-l-2 border-amber-400 pl-2.5 text-[12px] leading-snug text-ink-600">
            Probably more: sheet-metal roofs give off less heat than the satellite assumes, so they read too cold. Corrected for large metal roofs the area is {m.scenario_km2[0]}–{m.scenario_km2[1]} km²;
            {" "}{fmt.pct(m.kept[0])}–{fmt.pct(m.kept[1])} of today's zones stay, and the district ranking holds.
          </p>); })()}
      </div>
      <div className="grid grid-cols-2 gap-2">
        <Stat label="City median LST" value={fmt.c(s.lst_median_c)} sub="core summer 2026 mean" />
        <Stat label="City P90 LST" value={fmt.c(s.lst_p90_c)} sub="hottest 10% starts here" tone="hot" />
        <Stat label="Green reference" value={fmt.c(s.green_reference_c)} sub="tree canopy, NDVI ≥ 0.4" tone="cool" />
        <Stat label="Hot vs green" value={fmt.dc(s.lst_p90_c - s.green_reference_c)} sub="P90 minus green reference" tone="hot" />
      </div>
      <Section title="This date" aside={scene.scene_id}>
        <div className="grid grid-cols-3 gap-2">
          <Stat label="Median" value={fmt.c(scene.city_median_c)} />
          <Stat label="P90" value={fmt.c(scene.city_p90_c)} />
          <Stat label="Clear" value={fmt.pct(scene.clear_fraction)} />
        </div>
        <Note>Absolute LST shifts by several degrees between dates with the weather, so hotspots are defined relative to each date's city median.</Note>
      </Section>
      <Section title="Hottest districts" aside="median LST">
        <DistrictRank {...p} compact />
      </Section>
    </div>
  );
}

export function DistrictRank({ b, selected, onSelect, compact }: P & { compact?: boolean }) {
  const rows = [...b.districts.features].sort((a, c) => c.properties.lst_median - a.properties.lst_median);
  const [lo, hi] = b.meta.lst_domain_c;
  const min = Math.min(...rows.map((r) => r.properties.lst_median)) - 2;
  const max = Math.max(...rows.map((r) => r.properties.lst_p90)) + 0.5;
  const x = (v: number) => `${((v - min) / (max - min)) * 100}%`;
  return (
    <div className="space-y-1">
      {(compact ? rows.slice(0, 5) : rows).map((f) => {
        const d = f.properties;
        return (
          <button key={d.name} onClick={() => onSelect(d.name)}
                  className={`group grid w-full grid-cols-[104px_1fr_52px] items-center gap-2 rounded-md px-1.5 py-1 text-left text-[12px] hover:bg-ink-100 ${selected === d.name ? "bg-ink-100 ring-1 ring-ink-300" : ""}`}>
            <span className="truncate text-ink-800">{d.name}</span>
            <span className="relative h-3.5">
              <span className="absolute inset-y-[5px] rounded-full bg-ink-200" style={{ left: x(d.lst_median), width: `calc(${x(d.lst_p90)} - ${x(d.lst_median)})` }} />
              <span className="absolute top-0 size-3.5 -translate-x-1/2 rounded-full ring-2 ring-white" style={{ left: x(d.lst_median), background: lstColor(d.lst_median, [lo, hi]) }} />
              <span className="absolute top-[3px] h-2 w-[2px] -translate-x-1/2 bg-ink-500" style={{ left: x(d.lst_p90) }} />
            </span>
            <span className="text-right font-mono tabular-nums text-ink-900">{d.lst_median.toFixed(1)}°</span>
          </button>
        );
      })}
      {!compact && <Note>Dot = median LST, tick = P90 (hottest 10%). Click a district for its heat profile.</Note>}
    </div>
  );
}

export function Districts(p: P) {
  const rows = [...p.b.districts.features].sort((a, c) => c.properties.hotspot_share - a.properties.hotspot_share);
  return (
    <div className="space-y-5">
      <Section title="Median and P90 LST by district" aside="core summer 2026"><DistrictRank {...p} /></Section>
      <Section title="Share of territory in persistent hotspots">
        <table className="w-full text-[12px] tabular-nums">
          <thead className="text-[10.5px] uppercase tracking-wide text-ink-500">
            <tr><th className="py-1 text-left font-medium">District</th><th className="text-right font-medium">Area</th><th className="text-right font-medium">Hotspot</th><th className="text-right font-medium">Share</th><th className="text-right font-medium">vs green</th></tr>
          </thead>
          <tbody>
            {rows.map((f) => { const d = f.properties; return (
              <tr key={d.name} onClick={() => p.onSelect(d.name)} className={`cursor-pointer border-t border-ink-100 hover:bg-ink-50 ${p.selected === d.name ? "bg-ink-100" : ""}`}>
                <td className="py-1.5 text-ink-800">{d.name}</td>
                <td className="text-right font-mono text-ink-600">{d.area_km2.toFixed(0)}</td>
                <td className="text-right font-mono">{d.hotspot_area_km2.toFixed(1)}</td>
                <td className="text-right font-mono"><span className="inline-block min-w-10 rounded px-1" style={{ background: rampColor(TEMP_SEQ, d.hotspot_share * 1.6 + 0.05), color: d.hotspot_share > 0.3 ? "#fff" : "#18181b" }}>{fmt.pct(d.hotspot_share)}</span></td>
                <td className="text-right font-mono text-heat-700">{fmt.dc(d.anomaly_green)}</td>
              </tr>); })}
          </tbody>
        </table>
        <Note>Areas in km². "vs green" = district median LST minus the median LST of in-city green reference areas.</Note>
      </Section>
      <GreenNorm {...p} />
    </div>
  );
}

export function Drivers({ b }: P) {
  const dr = b.drivers;
  const factors = [...dr.factors].sort((a, c) => c.importance_share - a.importance_share);
  return (
    <div className="space-y-5">
      <Section title="What explains surface heat" aside={`${dr.model.name} · ${dr.unit}`}>
        <Note>By factor group: {dr.groups.map((g) => `${g.name} ${fmt.pct(g.share)}`).join(" · ")}.</Note>
        <div className="grid grid-cols-3 gap-2">
          <Stat label="R² (spatial CV)" value={dr.model.r2_cv.toFixed(2)} />
          <Stat label="RMSE" value={fmt.c(dr.model.rmse_c)} />
          <Stat label="Cells" value={fmt.int(dr.n)} />
        </div>
        <div className="space-y-2 pt-1">
          {factors.map((f) => (
            <div key={f.name} className="text-[12px]">
              <div className="flex justify-between"><span className="text-ink-800">{f.name}</span>
                <span className="font-mono tabular-nums text-ink-600">ρ {f.spearman_rho > 0 ? "+" : ""}{f.spearman_rho.toFixed(2)} · {fmt.pct(f.importance_share)}</span></div>
              <div className="mt-1 h-2 rounded-full bg-ink-100"><div className="h-2 rounded-full" style={{ width: fmt.pct(f.importance_share), background: f.spearman_rho > 0 ? "#b84f47" : "#2166ac" }} /></div>
            </div>
          ))}
        </div>
        <Note>Bar = share of model importance (mean |SHAP|, each factor with its 150–500 m surroundings). Colour: red goes with hotter surfaces, blue with cooler. ρ = Spearman correlation with the LST anomaly. R² is {dr.model.r2_random.toFixed(2)} on random folds and {dr.model.r2_leave_one_district_out.toFixed(2)} leaving a whole district out. These are {dr.wording}.</Note>
      </Section>
      <Section title="LST vs NDVI" aside={`${dr.scatter.length} sampled cells`}>
        <div className="h-52 -ml-3">
          <ResponsiveContainer>
            <ScatterChart margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
              <CartesianGrid stroke="#e4e4e7" strokeDasharray="2 3" />
              <XAxis type="number" dataKey="ndvi" name="NDVI" domain={[0, 0.8]} tick={{ fontSize: 10 }} tickCount={5} />
              <YAxis type="number" dataKey="lst" name="LST" unit="°" domain={["dataMin - 1", "dataMax + 1"]} tick={{ fontSize: 10 }} width={36} />
              <ZAxis range={[10, 10]} />
              <Tooltip cursor={false} formatter={(v) => (typeof v === "number" ? v.toFixed(2) : String(v))} />
              <Scatter data={dr.scatter} fill="#b84f47" fillOpacity={0.35} />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </Section>
      <Section title="Response curves" aside="binned mean LST">
        <div className="grid grid-cols-2 gap-2">
          {factors.filter((f) => f.curve.length > 1).map((f) => (
            <div key={f.name} className="rounded-lg bg-white p-2 ring-1 ring-ink-200/70">
              <div className="truncate text-[11px] text-ink-600">{f.name}</div>
              <div className="h-16"><ResponsiveContainer><LineChart data={f.curve} margin={{ top: 4, right: 4, bottom: 0, left: 4 }}>
                <XAxis dataKey="x" hide /><YAxis hide domain={["dataMin - 0.5", "dataMax + 0.5"]} />
                <Line dataKey="y" dot={false} strokeWidth={2} stroke={f.spearman_rho > 0 ? "#b84f47" : "#2166ac"} isAnimationActive={false} />
              </LineChart></ResponsiveContainer></div>
            </div>
          ))}
        </div>
      </Section>
      {dr.source.startsWith("MOCK") && <Badge tone="warn">Placeholder model — replace with the trained model's outputs</Badge>}
    </div>
  );
}

export function Priority({ b, onSelect, onFlyTo }: P) {
  const cells = b.grid.features as Feature<GeoJSON.Polygon, CellProps>[];
  const counts = cells.reduce<Record<string, number>>((a, f) => ((a[f.properties.action] = (a[f.properties.action] ?? 0) + 1), a), {});
  const top = [...cells].sort((a, c) => c.properties.priority - a.properties.priority).slice(0, 12);
  const area = (n: number) => (n * b.meta.grid_cell_m ** 2) / 1e6;
  return (
    <div className="space-y-5">
      <Section title="Where to act first">
        <div className="space-y-1.5">
          {(["act_first", "survey_non_green", "monitor"] as const).map((k) => (
            <div key={k} className="flex items-center gap-2 text-[12px]">
              <span className="size-3 rounded-sm" style={{ background: ACTION_COLORS[k] }} />
              <span className="flex-1 text-ink-800">{ACTION_LABELS[k]}</span>
              <span className="font-mono tabular-nums text-ink-600">{fmt.km2(area(counts[k] ?? 0))}</span>
            </div>
          ))}
        </div>
        <Note>Priority = ∛(Heat × Exposure × Green gap): a cell must score on all three to rank high. Industrial areas with few residents rank lower on priority than on heat alone. A screening for where to look first.</Note>
      </Section>
      <Section title="Top priority cells" aside="300 m">
        <div className="space-y-1">
          {top.map((f, i) => {
            const c = f.properties; const [x0, y0] = f.geometry.coordinates[0][0]; const [x1, y1] = f.geometry.coordinates[0][2];
            return (
              <button key={c.id} onClick={() => { onSelect(c.district); onFlyTo((x0 + x1) / 2, (y0 + y1) / 2); }}
                      className="grid w-full grid-cols-[20px_1fr_auto_auto] items-center gap-2 rounded-md px-1.5 py-1 text-left text-[12px] hover:bg-ink-100">
                <span className="font-mono text-ink-400">{i + 1}</span>
                <span className="truncate text-ink-800" title={c.action_text}>{c.district} <span className="text-ink-400">· {c.action_label}</span></span>
                <span className="font-mono tabular-nums text-heat-700">{fmt.c(c.lst_core_mean)}</span>
                <span className="w-9 rounded bg-violet-100 text-center font-mono text-violet-900">{c.priority.toFixed(0)}</span>
              </button>
            );
          })}
        </div>
      </Section>
    </div>
  );
}

export function Validation({ b, onFlyTo }: P) {
  const v = b.validation;
  const ok = v.reference_zones.filter((r) => r.pass).length;
  const dates = b.meta.scenes;
  return (
    <div className="space-y-5">
      <Section title="Do the hotspots stay put?" aside="same fixed °C scale">
        <div className="grid grid-cols-3 gap-1.5">
          {dates.map((s) => (
            <figure key={s.date} className="overflow-hidden rounded-md bg-ink-100 ring-1 ring-ink-200">
              <img src={rasterUrl(s.date)} alt={`LST ${s.date}`} className="aspect-square w-full object-cover [image-rendering:pixelated]" />
              <figcaption className="flex justify-between px-1.5 py-0.5 text-[10px] text-ink-600"><span>{fmt.date(s.date)}</span>{s.role === "holdout" && <span className="font-medium text-violet-700">hold-out</span>}</figcaption>
            </figure>
          ))}
        </div>
        <div className="grid grid-cols-2 gap-2">
          <Stat label="Hot overlap (Jaccard)" value={(v.pairwise_jaccard.reduce((a, x) => a + x.jaccard, 0) / v.pairwise_jaccard.length).toFixed(2)} sub={`mean over date pairs · ${v.chance_jaccard.toFixed(2)} expected by chance`} />
          <Stat label="District rank ρ" value={(v.district_rank_spearman.reduce((a, x) => a + x.rho, 0) / v.district_rank_spearman.length).toFixed(2)} sub="Spearman, mean over pairs" />
          <Stat label="Hold-out check" value={v.holdouts.map((h) => fmt.pct(h.persistent_hot_on_holdout)).join(" · ")} sub={`of hotspot pixels hot again on unseen ${v.holdouts.map((h) => fmt.date(h.date)).join(" and ")}`} />
          <Stat label="Reference zones" value={`${ok}/${v.reference_zones.length}`} sub="behave as expected" />
        </div>
      </Section>
      <Section title="Benchmark zones from the brief">
        <div className="space-y-1">
          {v.reference_zones.map((r) => (
            <button key={r.name} onClick={() => onFlyTo(r.lon, r.lat)} title={r.dates_as_expected ? `as expected on ${r.dates_as_expected} dates` : undefined} className="flex w-full items-center gap-2 rounded-md px-1.5 py-1 text-left text-[12px] hover:bg-ink-100">
              <span className={`size-2.5 rounded-full ${r.expected === "expected_hot" ? "bg-[#7f3b34]" : "bg-[#0e7490]"}`} />
              <span className="flex-1 truncate text-ink-800">{r.name}</span>
              <span className="font-mono tabular-nums text-ink-600">{fmt.dc(r.anomaly_urban)}</span>
              {r.pass == null ? <Badge>n/a</Badge> : r.pass ? <Badge tone="ok">pass</Badge> : <Badge tone="bad">fail</Badge>}
            </button>
          ))}
        </div>
        <Note>Zones were fixed from OpenStreetMap before any temperature was computed; markers sit inside each zone. Anomaly = mean LST of the zone minus the city median, averaged over all scenes.</Note>
      </Section>
      {(b.meta.research?.benchmarks || b.meta.research?.utfvi) && (
        <Section title="Against published studies of Tashkent">
          <table className="w-full text-[12px] tabular-nums">
            <thead className="text-[10.5px] uppercase tracking-wide text-ink-500">
              <tr><th className="py-1 text-left font-medium">Measure</th><th className="pl-3 text-right font-medium">Ours</th><th className="pl-3 text-right font-medium">Published</th></tr>
            </thead>
            <tbody>
              {(b.meta.research?.benchmarks ?? []).map((r) => (
                <tr key={r.what} className="border-t border-ink-100" title={r.source}>
                  <td className="py-1.5 text-ink-800">{r.what}<span className="block text-[10.5px] text-ink-500">{r.source}</span></td>
                  <td className="text-right align-top font-mono text-ink-900">{r.ours.toFixed(1)}{r.unit}</td>
                  <td className="text-right align-top font-mono text-ink-600">{r.published.toFixed(1)}{r.unit}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {b.meta.research?.utfvi && (
            <Note>
              The standard heat-stress index UTFVI agrees: {fmt.pct(b.meta.research.utfvi.strongest_in_hotspots)} of its strongest class ({fmt.pct(b.meta.research.utfvi.strongest_share, 1)} of the city) lies inside our persistent hotspots, which are the larger layer because they also require heat on most dates.
            </Note>
          )}
        </Section>
      )}
      <Section title="Technical checks">
        {v.checks.map((c) => (
          <div key={c.name} className="rounded-lg bg-white p-2.5 text-[12px] ring-1 ring-ink-200/70">
            <div className="flex justify-between"><span className="font-medium text-ink-800">{c.name}</span><Badge tone={c.status === "pass" ? "ok" : "warn"}>{c.status.replace(/_/g, " ")}</Badge></div>
            <code className="mt-1 block font-mono text-[11px] text-ink-600">{c.detail}</code>
          </div>
        ))}
      </Section>
    </div>
  );
}

export function Method({ b }: P) {
  const m = b.meta;
  return (
    <div className="space-y-5 text-[12px] leading-relaxed text-ink-700">
      <Section title="What is measured">
        <p>{m.variable}. Overpass {m.overpass_local_time}. Pixels {m.pixel_m} m (thermal band natively ~100 m); statistics on a {m.grid_cell_m} m grid.</p>
        <p className="rounded-lg bg-amber-50 p-2.5 text-amber-950 ring-1 ring-amber-200">{m.caveat}</p>
      </Section>
      <Section title="Hotspot rule">
        <ol className="list-decimal space-y-1 pl-4">
          <li>{m.hotspot_rule.anomaly}</li><li>{m.hotspot_rule.score}</li><li>Hot: {m.hotspot_rule.hot}</li><li>Zone: {m.hotspot_rule.zone}</li>
        </ol>
      </Section>
      <Section title="Priority index"><p>{m.priority_formula}</p></Section>
      <Section title="Scenes">
        <table className="w-full text-[11px]"><tbody>
          {m.scenes.map((s) => <tr key={s.date} className="border-t border-ink-100"><td className="py-1">{fmt.date(s.date)}</td><td className="font-mono text-ink-500">{s.scene_id}</td><td className="text-right">{s.role}</td></tr>)}
        </tbody></table>
      </Section>
      <Section title="Limitations"><ul className="list-disc space-y-1 pl-4">{m.limitations.map((l) => <li key={l}>{l}</li>)}</ul></Section>
      <Section title="Sources">{m.attribution.map((a) => <p key={a}>{a}</p>)}</Section>
    </div>
  );
}

export const PANELS: Record<EvidenceTab, (p: P) => React.ReactElement> = { overview: Overview, districts: Districts, drivers: Drivers, priority: Priority, validation: Validation, method: Method };

/** Public green space per resident against the national norm, and who lives within reach of cool green (ML steps 17, 20, 21). */
function GreenNorm(p: P) {
  const gn = p.b.meta.research?.green_norm;
  const rows = p.b.districts.features.map((f) => f.properties).filter((d) => d.green?.green_m2 != null)
    .sort((a, c) => (a.green!.green_m2 ?? 0) - (c.green!.green_m2 ?? 0));
  if (!gn || !rows.length) return null;
  const [lo, hi] = gn.m2;
  const max = Math.max(hi + 1, ...rows.map((d) => d.green!.green_m2 ?? 0));
  const x = (v: number) => `${(v / max) * 100}%`;
  const city = gn.city_access;
  return (
    <>
      <Section title="Public green space per resident" aside={`norm ${lo}–${hi} m²`}>
        <div className="space-y-1">
          {rows.map((d) => { const g = d.green!; return (
            <button key={d.name} onClick={() => p.onSelect(d.name)}
                    className={`grid w-full grid-cols-[104px_1fr_44px] items-center gap-2 rounded-md px-1.5 py-1 text-left text-[12px] hover:bg-ink-100 ${p.selected === d.name ? "bg-ink-100 ring-1 ring-ink-300" : ""}`}>
              <span className="truncate text-ink-800">{d.name}</span>
              <span className="relative h-3.5">
                <span className="absolute inset-y-[3px] left-0 rounded-sm bg-[#2f8f4e]/25" style={{ width: x(g.green_broad_m2 ?? 0) }} />
                <span className="absolute inset-y-[3px] left-0 rounded-sm bg-[#2f8f4e]" style={{ width: x(g.green_m2 ?? 0) }} />
                <span className="absolute inset-y-0 w-px bg-ink-900" style={{ left: x(lo) }} />
              </span>
              <span className="text-right font-mono tabular-nums text-ink-900">{(g.green_m2 ?? 0).toFixed(1)}</span>
            </button>); })}
        </div>
        <Note>
          m² per resident of parks, gardens and woods open to the public (dark bar), with squares, boulevards and verges (light bar); the line is the norm of {lo} m².
          City: {gn.city.public_green_m2_per_resident.toFixed(1)} m² ({gn.city.public_green_broad_m2_per_resident.toFixed(1)} m² with squares). Reaching {lo} m² would take about {fmt.int(Math.round(gn.city.gap_to_17_ha / 10) * 10)} ha of new public green.
          Norm: {gn.code}, {gn.source}; {gn.verify}.
        </Note>
      </Section>
      <Section title="Who lives within reach" aside="share of residents">
        <table className="w-full text-[12px] tabular-nums">
          <thead className="text-[10.5px] uppercase tracking-wide text-ink-500">
            <tr><th className="py-1 text-left font-medium">District</th><th className="text-right font-medium" title="within 300 m of a park that measurably cools">Cooling park</th><th className="text-right font-medium" title="within 800 m, 10 minutes on foot, of a park at least half shaded at 13:00">Shade, 10 min</th><th className="text-right font-medium" title="3 trees in view, 30% canopy around the home, a park within 300 m">3-30-300</th></tr>
          </thead>
          <tbody>
            {[...rows].sort((a, c) => (a.green!.near_cooling_park ?? 0) - (c.green!.near_cooling_park ?? 0)).map((d) => { const g = d.green!; return (
              <tr key={d.name} onClick={() => p.onSelect(d.name)} className={`cursor-pointer border-t border-ink-100 hover:bg-ink-50 ${p.selected === d.name ? "bg-ink-100" : ""}`}>
                <td className="py-1.5 text-ink-800">{d.name}</td>
                <td className="text-right font-mono">{fmt.pct(g.near_cooling_park ?? 0)}</td>
                <td className={`text-right font-mono ${(g.walk_refuge ?? 0) < 0.3 ? "text-heat-700" : ""}`}>{fmt.pct(g.walk_refuge ?? 0)}</td>
                <td className="text-right font-mono">{fmt.pct(g.rule_all ?? 0, 1)}</td>
              </tr>); })}
            <tr className="border-t border-ink-300 font-semibold"><td className="py-1.5 text-ink-900">City</td><td className="text-right font-mono">{fmt.pct(city.near_cooling_park ?? 0)}</td><td className="text-right font-mono">{fmt.pct(city.walk_refuge ?? 0)}</td><td className="text-right font-mono">{fmt.pct(city.rule_all ?? 0, 1)}</td></tr>
          </tbody>
        </table>
        <Note>Cooling park: within 300 m of a park that is measurably cooler than its streets. Shade, 10 min: within 800 m of a park at least half shaded at 13:00. 3-30-300: three trees in view, 30% canopy around the home and a park within 300 m, all three.</Note>
      </Section>
    </>
  );
}
