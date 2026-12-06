// Task panels of the rail: Heatwave (which facilities to protect first) and Check a plot (heat of a site and
// what greenery would change). Plant trees lives in PlannerPanel.tsx.
import { useEffect, useMemo, useState } from "react";
import type { Bundle } from "../lib/data";
import { fmt } from "../lib/colors";
import { downloadText } from "../lib/planner";
import { SITE_GROUPS, groupOf, kindName, loadSites, setActiveSites, type Site, type SiteGroup } from "../lib/sites";
import type { Tool } from "./MapView";
import type { Selection } from "../lib/area";
import { SEL_COLORS } from "../lib/area";
import { Btn, Icon, MapKey, Note, Section, Segmented, Stat, selectCls, type SwatchKind } from "./ui";
import { REFUGE_COLOR, loadParks, setActiveParks, type Parks } from "../lib/parks";

/** Surroundings at least this much hotter than the city median count as "hot" for a facility. */
const HOT_C = 1;
/** A shaded park within this distance is a 10-minute walk. */
const WALK_M = 800;
const fmtM = (m: number) => (m < 1000 ? `${Math.round(m / 10) * 10} m` : `${(m / 1000).toFixed(1)} km`);

// ------------------------------------------------------------------ Heatwave
export function HeatwavePanel({ b, selected, onFlyTo }: { b: Bundle; selected: string | null; onFlyTo: (lon: number, lat: number) => void }) {
  const [sites, setSites] = useState<Site[] | null>(null);
  const [group, setGroup] = useState<SiteGroup>("children");
  const [district, setDistrict] = useState<string | null>(selected);
  const [focus, setFocus] = useState<string | null>(null);
  const [limit, setLimit] = useState(25);
  const [parks, setParks] = useState<Parks | null>(null);
  useEffect(() => { loadSites().then(setSites); loadParks().then(setParks); }, []);
  useEffect(() => { if (selected) setDistrict(selected); }, [selected]);
  useEffect(() => setLimit(25), [group, district]);

  const districts = useMemo(() => b.districts.features.map((f) => f.properties.name).sort(), [b]);
  const rows = useMemo(() => (sites ?? [])
    .filter((s) => groupOf(s.kind) === group && (!district || s.district === district) && s.anomaly_c != null)
    .sort((x, y) => (y.anomaly_c ?? 0) - (x.anomaly_c ?? 0)), [sites, group, district]);
  const hot = rows.filter((s) => (s.anomaly_c ?? 0) >= HOT_C);
  const bare = hot.filter((s) => (s.canopy ?? 0) < 0.1);
  const farShade = hot.filter((s) => s.refuge && s.refuge.m > WALK_M);
  const hasRefuge = rows.some((s) => s.refuge);
  const g = SITE_GROUPS.find((x) => x.id === group)!;

  useEffect(() => { setActiveSites(sites ? { sites: rows, focus } : null); }, [rows, focus, sites]);
  useEffect(() => () => setActiveSites(null), []);
  // the shaded parks, and the one nearest the chosen site outlined
  const focusPark = rows.find((s) => s.id === focus)?.refuge?.park ?? null;
  useEffect(() => { setActiveParks(parks ? { parks, colorBy: "refuge", focus: focusPark } : null); }, [parks, focusPark]);
  useEffect(() => () => setActiveParks(null), []);

  const exportCsv = () => {
    const q = (v: string) => (/[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
    const lines = [
      `# Centrum Heat: ${g.label.toLowerCase()}${district ? ` in ${district}` : ""}, hottest surroundings first. anomaly_c = land surface temperature of the 100 m surroundings minus the city median, mean of the summer scenes (Landsat, ~11:04); not indoor or air temperature.`,
      "rank,osm_id,kind,name,district,lon,lat,anomaly_c,hot_share_of_scenes,canopy_share_100m,nearest_shaded_park,shaded_park_distance_m",
      ...rows.map((s, i) => [i + 1, s.id, s.kind, q(s.name ?? ""), s.district, s.lon.toFixed(5), s.lat.toFixed(5), (s.anomaly_c ?? 0).toFixed(2), (s.hot_freq ?? 0).toFixed(2), (s.canopy ?? 0).toFixed(3), q(s.refuge?.name ?? (s.refuge ? "unnamed park" : "")), s.refuge?.m ?? ""].join(",")),
    ];
    downloadText(`heat_${group}_${(district ?? "tashkent").toLowerCase().replace(/[^a-z]+/g, "_")}.csv`, lines.join("\n"));
  };

  if (!sites) return <Note>Loading schools, kindergartens and clinics…</Note>;
  if (!sites.length) return <Note>No facility data in this build. Run <code>pipeline/build_dashboard_data.py</code> to create <code>data/sites.geojson</code>.</Note>;

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-[22px] font-semibold leading-tight tracking-tight text-ink-900">
          {fmt.int(hot.length)} {g.label.toLowerCase()} stand in surroundings at least {HOT_C}&nbsp;°C hotter than the city
        </h2>
        <div className="mt-1.5" /><Note>
          Ranked by the surface temperature of the 100 m around each one{district ? ` in ${district}` : ""}. When Uzhydromet issues a heat warning, these are the first places for drinking water, shade and shorter outdoor hours.
        </Note>
      </div>

      <MapKey items={[
        ["dot", "Coloured dots:", `the listed ${g.short} whose 100 m surroundings are hotter than the city median; darker red means hotter (up to +4 °C and more). Cooler sites are left off the map.`, "#b2182b"],
        ["ring", "Black ring with a name:", "the site chosen in the list below.", "#18181b"],
        ["line", "Thick black line:", "the chosen district.", "#18181b"],
        ["outline", "Thin black outlines:", "persistent hotspots, hot on most summer scenes (toggle under Layers).", "#18181b"],
        ...(parks ? [["fill", "Blue patches:", "shaded parks, at least half the ground in shade at 13:00: the nearest cool place to bring children or patients. The chosen site's nearest one is outlined.", REFUGE_COLOR]] as [SwatchKind, string, string, string][] : []),
      ]} />

      <div className="space-y-2">
        <Segmented label="Kind of facility" value={group} onChange={setGroup} options={SITE_GROUPS.map((x) => ({ id: x.id, label: x.id === "children" ? "Schools, kindergartens" : x.id === "health" ? "Clinics, hospitals" : "Playgrounds" }))} />
        <select aria-label="District" value={district ?? ""} onChange={(e) => setDistrict(e.target.value || null)} className={`${selectCls} w-full`}>
          <option value="">Whole city</option>
          {districts.map((d) => <option key={d} value={d}>{d}</option>)}
        </select>
      </div>

      <div className={`grid gap-2 ${hasRefuge ? "grid-cols-2" : "grid-cols-3"}`}>
        <Stat label="Listed" value={fmt.int(rows.length)} sub={g.short} />
        <Stat label={`≥ ${HOT_C} °C hotter`} value={fmt.int(hot.length)} sub="than the city median" tone="hot" />
        <Stat label="Little shade" value={fmt.int(bare.length)} sub="of those, < 10% canopy" />
        {hasRefuge && <Stat label="Far from shade" value={fmt.int(farShade.length)} sub={`of those, > ${WALK_M} m (10 min walk) to a shaded park`} tone="hot" />}
      </div>

      <Section title="Hottest surroundings first" aside="vs city median">
        <div>
          {rows.slice(0, limit).map((s, i) => (
            <button key={s.id} type="button" onClick={() => { setFocus(s.id); onFlyTo(s.lon, s.lat); }}
                    className={`grid w-full grid-cols-[22px_1fr_auto] items-center gap-2 rounded-md px-1.5 py-1.5 text-left text-[12px] hover:bg-ink-100 ${focus === s.id ? "bg-ink-100 ring-1 ring-ink-300" : ""}`}>
              <span className="font-mono tabular-nums text-ink-400">{i + 1}</span>
              <span className="min-w-0">
                <span className="block truncate text-ink-900">{s.name ?? `Unnamed ${kindName(s.kind)}`}</span>
                <span className="block truncate text-[11px] text-ink-500">{kindName(s.kind)} · {s.district} · canopy {fmt.pct(s.canopy ?? 0)}</span>
                {s.refuge && <span className={`block truncate text-[11px] ${s.refuge.m > WALK_M ? "text-heat-700" : "text-ink-500"}`}>Shaded park {fmtM(s.refuge.m)}{s.refuge.name ? `: ${s.refuge.name}` : ""}</span>}
              </span>
              <span className={`text-right font-mono tabular-nums ${(s.anomaly_c ?? 0) >= HOT_C ? "text-heat-700" : "text-ink-700"}`}>{fmt.dc(s.anomaly_c)}</span>
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          {rows.length > limit && <Btn size="sm" onClick={() => setLimit(limit + 50)}>Show more</Btn>}
          <Btn size="sm" variant="primary" onClick={exportCsv}>{Icon.download}Export list (CSV)</Btn>
        </div>
      </Section>

      <Note>
        Surface temperature of the ground, roofs and roads around each site at the 11:04 overpass, averaged over the summer scenes. It ranks places; it is not the temperature indoors or the air children breathe.
        Sites come from OpenStreetMap, which misses some facilities.
      </Note>
    </div>
  );
}

// ------------------------------------------------------------------ Check a plot
export function CheckPlotPanel({ b, tool, onTool, selections, onCompareDistrict, onClear }: {
  b: Bundle; tool: Tool; onTool: (t: Tool) => void; selections: Selection[]; onCompareDistrict: (name: string) => void; onClear: () => void;
}) {
  const districts = useMemo(() => b.districts.features.map((f) => f.properties.name).sort(), [b]);
  const steps: [string, string][] = [
    ["Draw the plot", "a rectangle or a polygon around the site under review. It becomes area A."],
    ["Add a comparison", "draw a second area, or pick a district or an existing park, as area B."],
    ["Read the drawer", "surface temperature per scene at 30 m, the land-cover mix, and the tree-canopy what-if, for both areas side by side."],
  ];
  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-[22px] font-semibold leading-tight tracking-tight text-ink-900">How hot is this plot, and how much would greenery change it?</h2>
        <div className="mt-1.5" /><Note>For reviewing a development or a park project: the plot's surface heat on every summer scene, against the city and a comparison area, and the modelled effect of more tree canopy.</Note>
      </div>

      <MapKey items={[
        ["outline", "Dashed outlines with a letter:", "the areas you drew or added (A, B, …). Their numbers open on the right of the map.", "#4f46e5"],
        ["outline", "Thin black outlines:", "persistent hotspots, hot on most summer scenes.", "#18181b"],
        ["dot", "Blue and dark red dots:", "reference zones the method expects to be cool (parks, water) or hot (industry), used to check it.", "#0e7490"],
      ]} />

      <div className="space-y-2">
        <div className="flex gap-2">
          <Btn active={tool === "rect"} onClick={() => onTool(tool === "rect" ? "none" : "rect")} className="flex-1">{Icon.rect}Draw rectangle</Btn>
          <Btn active={tool === "poly"} onClick={() => onTool(tool === "poly" ? "none" : "poly")} className="flex-1">{Icon.poly}Draw polygon</Btn>
        </div>
        <select aria-label="Add a district as an area" value="" onChange={(e) => e.target.value && onCompareDistrict(e.target.value)} className={`${selectCls} w-full`}>
          <option value="">Or add a whole district as an area…</option>
          {districts.map((d) => <option key={d} value={d}>{d}</option>)}
        </select>
      </div>

      {selections.length > 0 && (
        <Section title="Areas on the map" aside={<button type="button" onClick={onClear} className="text-ink-600 underline decoration-ink-300 underline-offset-2 hover:text-ink-900">Clear</button>}>
          <div className="space-y-1">
            {selections.map((s) => (
              <div key={s.id} className="flex items-center gap-2 text-[12px] text-ink-800">
                <span className="grid size-5 place-items-center rounded-full text-[11px] font-semibold text-white" style={{ background: SEL_COLORS[s.id] }}>{s.id}</span>
                <span className="truncate">{s.name}</span>
                <span className="ml-auto text-[11px] text-ink-500">{s.source === "district" ? "district" : s.source === "rect" ? "rectangle" : "polygon"}</span>
              </div>
            ))}
          </div>
          <Note>The comparison is open on the right of the map.</Note>
        </Section>
      )}

      <Section title="How it works">
        <ol className="space-y-2">
          {steps.map(([t, d], i) => (
            <li key={t} className="grid grid-cols-[22px_1fr] gap-2 text-[12px] leading-snug">
              <span className="grid size-5 place-items-center rounded-full bg-ink-900 font-mono text-[11px] text-white">{i + 1}</span>
              <span><span className="font-semibold text-ink-900">{t}:</span> <span className="text-ink-600">{d}</span></span>
            </li>
          ))}
        </ol>
      </Section>

      <Note>
        The proposed rule that 30% of each new development be green can be tested here: the what-if slider adds tree canopy to the plot and shows the model-implied change of its surface temperature.
        It is an association learned across the city, not a forecast for one building.
      </Note>
    </div>
  );
}
