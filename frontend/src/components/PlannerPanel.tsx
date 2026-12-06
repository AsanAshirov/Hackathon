// "Plant trees" task: a tree budget planner for a hokimiyat greening department. Type how many saplings
// there are; the planner picks the cells (300 m blocks or the model's 90 m cells) where they cool the most
// residents and compares the result with two naive plans for the same budget. Logic lives in lib/planner.ts.
import { useEffect, useMemo, useRef, useState } from "react";
import type { Bundle } from "../lib/data";
import { fmt } from "../lib/colors";
import { COOLED_THRESHOLD_C, PLANTABLE_SHARE, STRATEGY_NAMES, WATER_NEAR_M, downloadText, loadCells, planAll, planCsv, planFeatures, ringFeatures, setActivePlan, siteCounts, sitesInPlan, type CellSet, type PlanResult, type Resolution, type Strategy } from "../lib/planner";
import { SITE_GROUPS, loadSitesByCell, setActiveSites, siteSummary, type Site } from "../lib/sites";
import { Bar, Btn, Icon, MapKey, Note, Section, Segmented, selectCls } from "./ui";

type Props = { b: Bundle; selected: string | null; onSelect: (d: string) => void; onFlyTo: (lon: number, lat: number) => void };

const VEG = "#2f8f4e";          // canopy / trees: the vegetation hue
const NAIVE = "#a8a49a";        // ink-400: the plans we argue against
const MIN = 500, MAX = 200_000;
const PRESETS = [1_000, 10_000, 50_000, 100_000];
const toSlider = (n: number) => Math.round((1000 * Math.log(n / MIN)) / Math.log(MAX / MIN));
const fromSlider = (t: number) => { const v = MIN * (MAX / MIN) ** (t / 1000); const p = 10 ** Math.floor(Math.log10(v) - 1); return Math.round(v / p) * p; };
const k = (v: number) => (v >= 10_000 ? `${(v / 1000).toFixed(0)}k` : fmt.int(Math.round(v)));

/** Counts up to the new value so a change of budget is visible as motion, not just a new number. */
function useCountUp(target: number, ms = 450) {
  const [v, setV] = useState(target);
  const from = useRef(target);
  useEffect(() => {
    const start = performance.now(), a = from.current;
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) { setV(target); from.current = target; return; }
    let raf = 0;
    const step = (t: number) => {
      const x = Math.min(1, (t - start) / ms), e = 1 - (1 - x) ** 3;
      const cur = a + (target - a) * e; setV(cur); from.current = cur;
      if (x < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [target, ms]);
  return v;
}

export default function PlannerPanel({ b, selected, onSelect, onFlyTo }: Props) {
  const [budget, setBudget] = useState(10_000);
  const [draft, setDraft] = useState("10,000");
  const [scope, setScope] = useState<string | null>(selected);
  const [show, setShow] = useState<"planner" | "both">("planner");
  const [after, setAfter] = useState(false);
  const [focus, setFocus] = useState<string | null>(null);
  const [res, setRes] = useState<Resolution>(300);
  const [waterOnly, setWaterOnly] = useState(false);
  const [set, setSet] = useState<CellSet | null>(null);
  const [missing90, setMissing90] = useState(false);
  const [sites, setSites] = useState<Map<string, Site[]>>(new Map());
  useEffect(() => {
    let live = true;
    loadCells(b, res).then((c) => { if (!live) return; if (c) setSet(c); else { setMissing90(true); setRes(300); } });
    loadSitesByCell(res).then((m) => { if (live) setSites(m); });
    setFocus(null);
    return () => { live = false; };
  }, [b, res]);
  useEffect(() => { if (selected) setScope(selected); }, [selected]);
  useEffect(() => setDraft(fmt.int(budget)), [budget]);

  const ready = set && set.res === res ? set : null;
  const plans = useMemo(() => (ready ? planAll(ready, budget, { district: scope, waterOnly }) : null), [ready, budget, scope, waterOnly]);
  const districts = useMemo(() => b.districts.features.map((f) => f.properties.name).sort(), [b]);

  // hand the plan, and the facilities inside it, to the map; clear both when the tab closes
  useEffect(() => {
    if (!plans) return;
    setActivePlan({ res, cells: planFeatures(plans.planner, res, sites), compare: show === "both" && !after ? ringFeatures(plans.hottest) : null, focus, after });
  }, [plans, show, focus, sites, res, after]);
  useEffect(() => { if (plans) setActiveSites({ sites: sitesInPlan(plans.planner, sites), focus: null, all: true }); }, [plans, sites]);
  useEffect(() => () => { setActivePlan(null); setActiveSites(null); }, []);

  if (!plans || !ready) return <Note>Loading the {res} m cells…</Note>;
  return <PlanBody {...{ b, budget, setBudget, draft, setDraft, scope, setScope, show, setShow, after, setAfter, focus, setFocus, sites, res, setRes, waterOnly, setWaterOnly, missing90, plans, tpp: ready.tpp, districts, onSelect, onFlyTo }} />;
}

type BodyProps = {
  b: Bundle; budget: number; setBudget: (n: number) => void; draft: string; setDraft: (s: string) => void;
  scope: string | null; setScope: (s: string | null) => void; show: "planner" | "both"; setShow: (s: "planner" | "both") => void;
  after: boolean; setAfter: (v: boolean) => void;
  focus: string | null; setFocus: (s: string | null) => void; sites: Map<string, Site[]>; res: Resolution; setRes: (r: Resolution) => void;
  waterOnly: boolean; setWaterOnly: (v: boolean) => void; missing90: boolean; plans: Record<Strategy, PlanResult>; tpp: number; districts: string[];
  onSelect: (d: string) => void; onFlyTo: (lon: number, lat: number) => void;
};

function PlanBody({ b, budget, setBudget, draft, setDraft, scope, setScope, show, setShow, after, setAfter, focus, setFocus, sites, res, setRes, waterOnly, setWaterOnly, missing90, plans, tpp, districts, onSelect, onFlyTo }: BodyProps) {
  const p = plans.planner, h = plans.hottest;
  const unit = res === 300 ? "blocks" : "cells";

  const cooled = useCountUp(p.peopleCooled);
  const sp = useMemo(() => siteCounts(p, sites), [p, sites]);
  const ratio = h.peopleCooled > 0 ? p.peopleCooled / h.peopleCooled : null;
  const full = budget > p.capacity;  // more trees than the eligible cells can take
  const area = `${scope ?? "Tashkent"}'s ${unit}${waterOnly ? ` near water` : ""}`;
  const commit = (s: string) => { const n = Number(s.replace(/[^\d]/g, "")); if (n > 0) setBudget(Math.min(MAX * 5, Math.max(50, n))); else setDraft(fmt.int(budget)); };

  const byDistrict = useMemo(() => {
    const m = new Map<string, { trees: number; cooled: number }>();
    for (const c of p.cells) { const r = m.get(c.district) ?? { trees: 0, cooled: 0 }; r.trees += c.trees; r.cooled += c.coolingC >= COOLED_THRESHOLD_C ? c.population : 0; m.set(c.district, r); }
    return [...m.entries()].sort((x, y) => y[1].trees - x[1].trees);
  }, [p]);

  const rows: [string, (s: Strategy) => string][] = [
    [res === 300 ? "Blocks planted" : "Cells planted", (s) => fmt.int(plans[s].cells.length)],
    [`Residents in those ${unit}`, (s) => k(plans[s].peopleReached)],
    [`Residents cooled ≥ ${COOLED_THRESHOLD_C} °C`, (s) => k(plans[s].peopleCooled)],
    ["Resident-degrees of cooling", (s) => k(plans[s].personDegrees)],
    ...(sites.size ? [[`Schools, kindergartens cooled ≥ ${COOLED_THRESHOLD_C} °C`, (s: Strategy) => fmt.int(siteCounts(plans[s], sites).children)] as [string, (s: Strategy) => string]] : []),
  ];
  const order: Strategy[] = ["planner", "hottest", "even"];
  const maxPd = Math.max(...order.map((s) => plans[s].personDegrees), 1);
  const exportCsv = () => downloadText(`planting_list_${(scope ?? "tashkent").toLowerCase().replace(/[^a-z]+/g, "_")}_${budget}_${res}m.csv`, planCsv(p, res, scope, sites));
  const nearWater = p.cells.filter((c) => c.water_m != null && c.water_m <= WATER_NEAR_M).reduce((s, c) => s + c.trees, 0);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-[22px] font-semibold leading-[1.2] tracking-tight text-ink-900">
          {fmt.int(full ? p.capacity : budget)} trees can cool the {unit} of {fmt.int(Math.round(cooled))} residents by at least {COOLED_THRESHOLD_C}&nbsp;°C
        </h2>
        {full && (
          <div role="status" className="mt-3 rounded-md bg-amber-50 px-3 py-2 text-[12.5px] leading-snug text-amber-950 ring-1 ring-inset ring-amber-300">
            <b className="font-semibold">Only about {fmt.int(p.capacity)} of the {fmt.int(budget)} trees fit.</b> {area} have room for no more
            (at most {fmt.pct(PLANTABLE_SHARE)} of their open ground). {fmt.int(budget - p.capacity)} trees are left over: choose a wider area{waterOnly ? ", drop the water filter" : ""} or fewer trees.
          </div>
        )}
        <p className="mt-2 text-[13px] leading-relaxed text-ink-700">
          {full && ratio != null && ratio < 1.15
            ? <>Every plan fills all the room there is, so planting the hottest places first would cool about as many residents ({fmt.int(Math.round(h.peopleCooled))}). The planner only pays off when trees are scarce.</>
            : h.peopleCooled < 1
            ? h.peopleReached < 1
              ? <>Planted in the hottest places first, the same trees would cool <b className="font-semibold">nobody</b>: no one lives in the hottest blocks{scope ? ` of ${scope}` : ""}.</>
              : <>Planted in the hottest places first, the same trees would cool <b className="font-semibold">nobody</b> by a full degree.</>
            : ratio != null && ratio >= 1.15
              ? <>Planted in the hottest places first, they would cool only {fmt.int(Math.round(h.peopleCooled))} residents, <b className="font-semibold">{ratio >= 10 ? Math.round(ratio) : ratio.toFixed(1)} times</b> fewer.</>
              : <>Planted in the hottest places first, they would cool about as many residents ({fmt.int(Math.round(h.peopleCooled))}): here the hottest {unit} are also where people live.</>}
          {sites.size > 0 && (sp.children + sp.health + sp.play > 0) && (
            <> The cooled {unit} hold {SITE_GROUPS.filter((g) => sp[g.id] > 0).map((g, i, a) => <span key={g.id}>{i ? (i === a.length - 1 ? " and " : ", ") : ""}{sp[g.id]} {g.short}</span>)}.</>
          )}
        </p>
      </div>

      <div className="space-y-1.5">
        <div className="flex items-center gap-2 text-[12px] text-ink-500">Map shows
          <Segmented label="Map shows" value={after ? "after" : "today"} onChange={(v) => setAfter(v === "after")}
                     options={[{ id: "today", label: "Today" }, { id: "after", label: "After planting" }]} />
        </div>
        {after && <Note>
          The planned {unit} are drawn at their modelled surface temperature after the trees grow in{res === 90 ? "; in 3D the 300 m columns sink by the average of the 90 m cells inside them" : "; in 3D their columns sink"}.
          Turn on Surface temp. or Anomaly to compare with the cells around them. Late-morning surface temperature, an upper bound; not air temperature.
        </Note>}
      </div>

      <MapKey items={[
        ["outline", `Green squares:`, `the ${res} m ${unit} the planner picked. Hover one for its trees, cooling, residents and water.${after ? " Filled: their surface temperature after planting." : ""}`, "#2f8f4e"],
        ["pixels", "Green patches inside them (zoom in):", "30 m open ground that is bare or sparsely grown, not building, road, tree canopy or water: where saplings could go. A site visit confirms."],
        ["dot", "Coloured dots:", "schools, kindergartens, clinics and playgrounds inside the planned cells; red: surroundings hotter than the city, blue: cooler.", "#d6604d"],
        ...(show === "both" ? [["fill", "Grey squares:", "the same trees planted in the hottest places first, for comparison.", "#45423b99"] as ["fill", string, string, string]] : []),
        ["outline", "Thick black square:", "the cell chosen in the list below.", "#18181b"],
      ]} />

      <Section title="Trees and area">
        <div className="flex items-center gap-2">
          <label className="flex h-8 flex-1 items-center gap-1.5 rounded-md bg-white px-2.5 ring-1 ring-inset ring-ink-200 focus-within:ring-ink-900">
            <input aria-label="Number of trees" inputMode="numeric" value={draft} onChange={(e) => setDraft(e.target.value)}
                   onBlur={(e) => commit(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") commit((e.target as HTMLInputElement).value); }}
                   className="w-full min-w-0 bg-transparent text-[13px] font-semibold text-ink-900 outline-none" />
            <span className="text-[12px] text-ink-500">trees</span>
          </label>
          <select aria-label="Area to plant" value={scope ?? ""} onChange={(e) => { const v = e.target.value || null; setScope(v); if (v) onSelect(v); }} className={`${selectCls} h-8 w-40`}>
            <option value="">Whole city</option>
            {districts.map((d) => <option key={d} value={d}>{d}</option>)}
          </select>
        </div>
        <input type="range" aria-label="Number of trees, slider" min={0} max={1000} value={toSlider(Math.min(MAX, budget))} onChange={(e) => setBudget(fromSlider(+e.target.value))} className="w-full accent-ink-900" />
        <div className="flex gap-1.5">
          {PRESETS.map((n) => <Btn key={n} size="sm" active={budget === n} onClick={() => setBudget(n)}>{k(n)}</Btn>)}
        </div>
        <div className="flex items-center gap-2 text-[12px] text-ink-500">Cell size
          <Segmented label="Cell size" value={String(res) as "300" | "90"} onChange={(v) => setRes(Number(v) as Resolution)}
                     options={[{ id: "300", label: "300 m blocks" }, ...(missing90 ? [] : [{ id: "90" as const, label: "90 m cells" }])]} />
        </div>
        <label className="flex items-start gap-2 text-[12.5px] text-ink-800">
          <input type="checkbox" checked={waterOnly} onChange={(e) => setWaterOnly(e.target.checked)} className="mt-0.5 accent-ink-900" />
          <span>Only {unit} within {WATER_NEAR_M} m of a canal, river or ariq <span className="text-ink-500">(for watering)</span></span>
        </label>
        <Note>
          Enter the saplings you have, for the city or one district. The planner picks the {unit} where they cool the most residents.
          {res === 90 ? " 90 m is the cell the heat model itself works on, close to the 100 m of the satellite's thermal band: the finest scale the data supports." : " Switch to 90 m cells for street-block detail."}
        </Note>
      </Section>

      <Section title="Same trees, three plans" aside={`${fmt.int(budget)} trees`}>
        <div className="space-y-2">
          {order.map((s) => (
            <div key={s} className="grid grid-cols-[124px_1fr_44px] items-center gap-2.5 text-[12.5px]" title={`${STRATEGY_NAMES[s]}: ${fmt.int(Math.round(plans[s].personDegrees))} resident-degrees of surface cooling`}>
              <span className={s === "planner" ? "font-medium text-ink-900" : "text-ink-700"}>{STRATEGY_NAMES[s]}</span>
              <Bar value={plans[s].personDegrees} max={maxPd} color={s === "planner" ? VEG : NAIVE} />
              <span className="text-right tabular-nums text-ink-900">{k(plans[s].personDegrees)}</span>
            </div>
          ))}
        </div>
        <table className="w-full text-[12px]">
          <thead><tr className="text-ink-500"><th className="py-1 text-left font-normal" />{order.map((s) => <th key={s} className="py-1 pl-2 text-right font-normal">{s === "planner" ? "Planner" : s === "hottest" ? "Hottest" : "Even"}</th>)}</tr></thead>
          <tbody className="divide-y divide-ink-100">
            {rows.map(([label, f]) => (
              <tr key={label}><td className="py-1.5 text-ink-600">{label}</td>{order.map((s) => <td key={s} className={`py-1.5 pl-2 text-right tabular-nums ${s === "planner" ? "font-medium text-ink-900" : "text-ink-700"}`}>{f(s)}</td>)}</tr>
            ))}
          </tbody>
        </table>
        <div className="flex items-center gap-2 text-[12px] text-ink-500">On the map
          <Segmented label="Plans on the map" value={show} onChange={setShow} options={[{ id: "planner", label: "Planner" }, { id: "both", label: "Planner and hottest-first" }]} />
        </div>
        <Note>Resident-degrees: residents of each planted block times its modelled surface cooling, summed. Spreading trees evenly gives every block a few, too few to cool any of them by a degree.</Note>
      </Section>

      {!scope && byDistrict.length > 1 && (
        <Section title="Trees by district" aside="planner">
          <div className="space-y-1.5">
            {byDistrict.map(([d, r]) => (
              <button key={d} type="button" onClick={() => setScope(d)} title={`Plan ${d} only`}
                      className="grid w-full grid-cols-[112px_1fr_52px] items-center gap-2.5 rounded-md px-1 py-0.5 text-left text-[12.5px] hover:bg-ink-100">
                <span className="truncate text-ink-800">{d}</span>
                <Bar value={r.trees} max={byDistrict[0][1].trees} color={VEG} />
                <span className="text-right tabular-nums text-ink-900">{fmt.int(r.trees)}</span>
              </button>
            ))}
          </div>
          <Note>Each district hokimiyat gets its own list: choose a district above or export the city list.</Note>
        </Section>
      )}

      <Section title="Planting list" aside={`${fmt.int(p.cells.length)} ${unit} of ${res} m`}>
        <div>
          {p.cells.slice(0, 12).map((c) => (
            <button key={c.id} type="button" onClick={() => { setFocus(c.id); onFlyTo(c.lon, c.lat); }} title={c.action}
                    className={`grid w-full grid-cols-[22px_1fr_auto] items-center gap-2 rounded-md px-1.5 py-1.5 text-left text-[12.5px] hover:bg-ink-100 ${focus === c.id ? "bg-ink-100 ring-1 ring-inset ring-ink-300" : ""}`}>
              <span className="tabular-nums text-ink-400">{c.order}</span>
              <span className="min-w-0">
                <span className="block truncate text-ink-900">{c.district} <span className="text-ink-500">· {fmt.int(c.trees)} trees · {fmt.int(Math.round(c.population))} residents</span></span>
                <span className="block truncate text-[12px] text-ink-500">canopy {fmt.pct(c.canopy)} → {fmt.pct(c.canopy + c.pp / 100)} · {c.water_m == null ? "water: no data" : c.water_m === 0 ? "canal crosses it" : `water ${fmt.int(c.water_m)} m`}{sites.has(c.id) ? ` · ${siteSummary(sites.get(c.id), 2)}` : ""}</span>
              </span>
              <span className="text-right text-[12.5px] font-medium tabular-nums text-ink-900">{fmt.dc(-c.coolingC)}</span>
            </button>
          ))}
        </div>
        {p.cells.length > 12 && <Note>And {fmt.int(p.cells.length - 12)} more {unit} in the exported list.</Note>}
        {p.treesUsed > 0 && <Note>{fmt.pct(nearWater / p.treesUsed)} of these trees go to {unit} within {WATER_NEAR_M} m of a canal, river or ariq. Trees without irrigation are the first to die in Tashkent's summers.</Note>}
        <Btn variant="primary" onClick={exportCsv} disabled={!p.cells.length}>{Icon.download}Export planting list (CSV)</Btn>
      </Section>

      <Section title="How it decides">
        <Note>
          Cooling per block comes from the pipeline's tree-canopy scenarios (+5, +10, +20 points of canopy, re-predicted by the LightGBM model), interpolated in between.
          About {tpp < 10 ? tpp.toFixed(1) : tpp.toFixed(0)} trees add one point of canopy to a {res} m {res === 300 ? "block" : "cell"}; at most {fmt.pct(PLANTABLE_SHARE)} of the ground that is not building, road or existing canopy is
          assumed plantable. The planner aims at the headline number: it first brings blocks to at least {COOLED_THRESHOLD_C} °C of cooling, the most residents per tree first, then puts any trees left where they add the most cooling. It also tries pure most-cooling-per-tree and keeps whichever cools more residents.
        </Note>
        <Note>
          These are model-implied associations for late-morning land surface temperature, an upper bound and not a forecast of air temperature. Residents are modelled from official district totals.
          The cells say where to plant; the 30 m open-ground layer narrows down the spots; a site visit decides whether a street or courtyard can take trees.
          Distance to water uses canals, rivers, streams and ariqs mapped in OpenStreetMap, which misses some ariqs.
        </Note>
        {b.meta.research?.cool_surfaces && (() => {
          const r = b.meta.research.cool_surfaces.find((x) => x.scope === "city" && x.lever === "cool roofs");
          const n = b.hotspots.features.filter((f) => f.properties.levers?.first === "cool roofs").length;
          return r ? <Note>
            Trees are not the only lever. Coating every roof (about {fmt.pct((r.treated_pct ?? 0) / 100)} of the city) would cool surfaces by roughly {Math.abs(r.model_c ?? 0).toFixed(1)}–{Math.abs(r.energy_c ?? 0).toFixed(1)} °C and needs no water;
            in {n} of the {b.hotspots.features.length} persistent hotspots it is the bigger lever (open a hotspot to compare).
          </Note> : null;
        })()}
      </Section>
    </div>
  );
}
