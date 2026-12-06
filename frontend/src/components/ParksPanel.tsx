// Parks task: which green spaces cool the streets around them, which do not and why, and which give shade at midday.
// Data: data/parks.geojson (ML step 20, park cooling cards) and meta.research.parks.
import { useEffect, useMemo, useState } from "react";
import type { Bundle } from "../lib/data";
import { fmt } from "../lib/colors";
import { downloadText } from "../lib/planner";
import { PARK_COLORS, REFUGE_COLOR, isRefuge, loadParks, parkName, setActiveParks, type ParkProps, type Parks } from "../lib/parks";
import { Bar, Btn, Icon, MapKey, Note, Section, Segmented, Stat, selectCls } from "./ui";

type View = "work" | "cools" | "refuges";
const VIEWS: { id: View; label: string }[] = [{ id: "work", label: "Need work" }, { id: "cools", label: "Cool" }, { id: "refuges", label: "Shaded refuges" }];

export default function ParksPanel({ b, selected, onFlyTo }: { b: Bundle; selected: string | null; onFlyTo: (lon: number, lat: number) => void }) {
  const [parks, setParks] = useState<Parks | null | undefined>(undefined);
  const [view, setView] = useState<View>("work");
  const [district, setDistrict] = useState<string | null>(selected);
  const [focus, setFocus] = useState<string | null>(null);
  const [limit, setLimit] = useState(20);
  useEffect(() => { loadParks().then(setParks); }, []);
  useEffect(() => { if (selected) setDistrict(selected); }, [selected]);
  useEffect(() => setLimit(20), [view, district]);
  const s = b.meta.research?.parks;

  const inArea = useMemo(() => (parks?.features ?? []).filter((f) => !district || f.properties.district === district), [parks, district]);
  const rows = useMemo(() => {
    const ps = inArea.map((f) => f.properties).filter((p) => p.kind !== "cemetery" || view !== "refuges");
    if (view === "cools") return ps.filter((p) => p.resolved && p.cools).sort((x, y) => (y.cooling_c ?? 0) - (x.cooling_c ?? 0));
    if (view === "refuges") return ps.filter(isRefuge).sort((x, y) => y.shade13 * y.area_ha - x.shade13 * x.area_ha);
    // need work: measurable and not cooling, or losing greenness; largest first (most residents affected)
    return ps.filter((p) => (p.resolved && !p.cools) || p.falling).sort((x, y) => y.residents_300m - x.residents_300m);
  }, [inArea, view]);

  // the map shows every park of the area; the list's view picks the colouring
  useEffect(() => {
    if (!parks) return;
    setActiveParks({ parks: { ...parks, features: inArea }, colorBy: view === "refuges" ? "refuge" : "card", focus });
  }, [parks, inArea, view, focus]);
  useEffect(() => () => setActiveParks(null), []);

  const districts = useMemo(() => b.districts.features.map((f) => f.properties.name).sort(), [b]);
  if (parks === undefined) return <Note>Loading park cards…</Note>;
  if (!parks || !s) return <Note>No park cards in this build. Run the ML research steps (s20) and <code>pipeline/build_dashboard_data.py</code>.</Note>;

  const all = inArea.map((f) => f.properties);
  const resolved = all.filter((p) => p.resolved), cool = resolved.filter((p) => p.cools);
  const refuges = all.filter(isRefuge);
  const exportCsv = () => {
    const q = (v: string) => (/[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
    const lines = [
      `# Centrum Heat: park cooling cards${district ? ` in ${district}` : ""} (${VIEWS.find((v) => v.id === view)!.label.toLowerCase()}). contrast_c = streets within 300 m minus the park, land surface temperature at ~11:04, mean of 9 summer scenes; shade_13 = share of the park's ground in shade at 13:00.`,
      "id,name,kind,district,area_ha,card,cools,contrast_c,cooling_c,reach_m,canopy,shade_13,refuge,greenness_falling,residents_300m,action,lon,lat",
      ...rows.map((p) => [p.id, q(parkName(p)), p.kind, p.district, p.area_ha, q(p.card), p.cools, p.contrast_c ?? "", p.cooling_c ?? "", p.reach_m ?? "", p.canopy, p.shade13, q(p.refuge), p.falling, Math.round(p.residents_300m), q(p.action), p.lon, p.lat].join(",")),
    ];
    downloadText(`parks_${view}_${(district ?? "tashkent").toLowerCase().replace(/[^a-z]+/g, "_")}.csv`, lines.join("\n"));
  };

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-[22px] font-semibold leading-tight tracking-tight text-ink-900">
          {cool.length} of {resolved.length} parks the satellite can measure cool the streets around them
        </h2>
        <div className="mt-1.5" /><Note>
          {district ? `${district}: ` : ""}{all.length} green spaces of at least 0.5 ha. The other {all.length - resolved.length} are narrower than one 100 m thermal pixel: their effect is unknown, not zero.
          What decides it is trees: every measurable park with at least half its ground under tree canopy cools; below 30% canopy fewer than a third do.
        </Note>
      </div>

      <MapKey items={[
        ["fill", "Green:", `cools the streets within 300 m (median ${s.median_cooling_c} °C, reaching about ${Math.round(s.median_reach_m)} m).`, PARK_COLORS.cools],
        ["fill", "Violet:", "measured, but no cooler than its surroundings: too little canopy, or dry.", PARK_COLORS.warm],
        ["fill", "Grey:", "too narrow for the 100 m thermal pixel to tell.", PARK_COLORS.unknown],
        ["fill", "Blue (Shaded refuges):", "at least half the ground in shade at 13:00: where to send people at midday.", REFUGE_COLOR],
        ["outline", "Black outline:", "the park chosen in the list.", "#18181b"],
      ]} />

      <div className="grid grid-cols-3 gap-2">
        <Stat label="Cool" value={fmt.int(cool.length)} sub={`of ${resolved.length} measurable`} tone="cool" />
        <Stat label="Don't cool" value={fmt.int(resolved.length - cool.length)} sub="measured, not cooler" tone="hot" />
        <Stat label="Shaded refuges" value={fmt.int(refuges.length)} sub="half shaded at 13:00" />
      </div>

      <Section title="Tree canopy decides it" aside="whole city">
        <div className="space-y-1.5">
          {s.by_canopy.map((r) => (
            <div key={r.band} className="grid grid-cols-[92px_1fr_70px] items-center gap-2.5 text-[12px]">
              <span className="text-ink-700">canopy {r.band}</span>
              <Bar value={r.share_cool ?? 0} max={1} color={PARK_COLORS.cools} />
              <span className="text-right tabular-nums text-ink-900">{fmt.pct(r.share_cool ?? 0)} cool</span>
            </div>
          ))}
        </div>
        <Note>Share of the measurable parks in each canopy band that are significantly cooler than the streets around them. Size and shape matter much less.</Note>
      </Section>

      <div className="space-y-2">
        <Segmented label="Which parks" value={view} onChange={setView} options={VIEWS} />
        <select aria-label="District" value={district ?? ""} onChange={(e) => setDistrict(e.target.value || null)} className={`${selectCls} w-full`}>
          <option value="">Whole city</option>
          {districts.map((d) => <option key={d} value={d}>{d}</option>)}
        </select>
      </div>

      <Section title={view === "work" ? "Measured not cooling, or losing green" : view === "cools" ? "Coolest first" : "Most shade first"} aside={view === "refuges" ? "shade at 13:00" : view === "cools" ? "cooler by" : "residents within 300 m"}>
        <div>
          {rows.length === 0 && <Note>None here.</Note>}
          {rows.slice(0, limit).map((p, i) => (
            <button key={p.id} type="button" onClick={() => { setFocus(p.id); onFlyTo(p.lon, p.lat); }}
                    className={`grid w-full grid-cols-[22px_1fr_auto] items-start gap-2 rounded-md px-1.5 py-1.5 text-left text-[12px] hover:bg-ink-100 ${focus === p.id ? "bg-ink-100 ring-1 ring-ink-300" : ""}`}>
              <span className="pt-px font-mono tabular-nums text-ink-400">{i + 1}</span>
              <span className="min-w-0">
                <span className="block truncate text-ink-900">{parkName(p)}</span>
                <span className="block truncate text-[11px] text-ink-500">{p.district} · {p.area_ha} ha · canopy {fmt.pct(p.canopy)} · shade {fmt.pct(p.shade13)}</span>
                {view === "work" && <span className="block text-[11px] leading-snug text-ink-600">{actionText(p)}</span>}
              </span>
              <span className="pt-px text-right font-mono tabular-nums text-ink-800">
                {view === "refuges" ? fmt.pct(p.shade13) : view === "cools" ? fmt.dc(-(p.cooling_c ?? 0)) : fmt.int(Math.round(p.residents_300m / 100) * 100)}
              </span>
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          {rows.length > limit && <Btn size="sm" onClick={() => setLimit(limit + 40)}>Show more</Btn>}
          <Btn size="sm" variant="primary" onClick={exportCsv}>{Icon.download}Export list (CSV)</Btn>
        </div>
      </Section>

      <Note>
        Surface temperature at the 11:04 overpass, nine summer scenes. A park whose surface is cooler is not always cooler to stand in: lawn without shade can feel as hot as the street at midday,
        which is why refuges are ranked by shade, not by surface temperature. Cemeteries are counted for cooling but not offered as refuges. Parks come from OpenStreetMap.
      </Note>
    </div>
  );
}

/** The card's advice, as the ML step wrote it. */
function actionText(p: ParkProps): string {
  return p.action.charAt(0).toUpperCase() + p.action.slice(1) + ".";
}
