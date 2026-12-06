// Sidebar: a slim rail of tasks on the left, the panel for the chosen task beside it.
// The rail is ordered by who uses the atlas: the overview, then three tasks that each serve one kind of user
// (plant trees, prepare for a heatwave, check a plot), then the evidence behind them.
import type { ReactNode } from "react";
import type { Bundle, Health } from "../lib/data";
import type { Selection } from "../lib/area";
import type { Tool } from "./MapView";
import { PANELS, type Tab } from "./Panels";
import ParksPanel from "./ParksPanel";
import PlannerPanel from "./PlannerPanel";
import { CheckPlotPanel, HeatwavePanel } from "./TaskPanels";
import { Icon } from "./ui";

type Item = { id: Tab; label: string; icon: ReactNode; title: string; user?: string; decides: string; group: "home" | "act" | "evidence" | "ref" };
export const ITEMS: Item[] = [
  { id: "overview", label: "Overview", icon: Icon.overview, title: "Overview", decides: "Where Tashkent's surfaces overheat, and how many people live there", group: "home" },
  { id: "plant", label: "Plant", icon: Icon.tree, title: "Plant trees", user: "district hokimiyats and Yashil Makon", decides: "where this season's saplings cool the most residents", group: "act" },
  { id: "heatwave", label: "Heatwave", icon: Icon.heat, title: "Prepare for a heatwave", user: "emergency services, health and education departments", decides: "which schools, kindergartens and clinics to protect first", group: "act" },
  { id: "parks", label: "Parks", icon: Icon.park, title: "Parks that cool", user: "Yashil Makon and park managers", decides: "which parks cool the streets, which need trees or water, and where to find shade at midday", group: "act" },
  { id: "plot", label: "Plot", icon: Icon.plot, title: "Check a plot", user: "planners and project reviewers", decides: "how hot a site is, and what more greenery would change", group: "act" },
  { id: "districts", label: "Districts", icon: Icon.districts, title: "Districts", decides: "How the 12 districts compare", group: "evidence" },
  { id: "drivers", label: "Drivers", icon: Icon.drivers, title: "Drivers", decides: "What makes surfaces hot: bare ground, missing trees, buildings", group: "evidence" },
  { id: "priority", label: "Priority", icon: Icon.priority, title: "Priority", decides: "Where heat, residents and missing green overlap", group: "evidence" },
  { id: "validation", label: "Checks", icon: Icon.validation, title: "Validation", decides: "Whether the hotspots hold on scenes the method never saw", group: "evidence" },
  { id: "method", label: "Method", icon: Icon.method, title: "Method and data", decides: "Data, rules and limits", group: "ref" },
];

type Props = {
  b: Bundle; health: Health | null; tab: Tab; onTab: (t: Tab) => void; open: boolean; onOpen: (v: boolean) => void;
  date: string; selected: string | null; onSelect: (d: string | null) => void; onFlyTo: (lon: number, lat: number) => void;
  tool: Tool; onTool: (t: Tool) => void; selections: Selection[]; onCompareDistrict: (name: string) => void; onClearSelections: () => void;
};

export default function Sidebar(p: Props) {
  const item = ITEMS.find((i) => i.id === p.tab)!;
  const go = (t: Tab) => { if (t === p.tab && p.open) p.onOpen(false); else { p.onTab(t); p.onOpen(true); } };
  const railBtn = (i: Item) => {
    const on = p.tab === i.id && p.open;
    return (
      <button key={i.id} type="button" onClick={() => go(i.id)} aria-current={on ? "page" : undefined} title={i.user ? `${i.title}: for ${i.user}` : i.title}
              className={`relative flex w-full flex-col items-center gap-1 py-2 text-[11px] font-medium ${on ? "text-ink-900" : "text-ink-500 hover:text-ink-900"}`}>
        {on && <span className="absolute inset-y-1.5 left-0 w-[3px] rounded-r bg-ink-900" />}
        <span className={`grid size-8 place-items-center rounded-lg ${on ? "bg-ink-100" : ""}`}>{i.icon}</span>
        {i.label}
      </button>
    );
  };
  const group = (g: Item["group"], label?: string) => (
    <div className="w-full">
      {label && <div className="mb-0.5 mt-1 text-center text-[11px] text-ink-400">{label}</div>}
      {ITEMS.filter((i) => i.group === g).map(railBtn)}
    </div>
  );

  let body: ReactNode;
  if (p.tab === "plant") body = <PlannerPanel b={p.b} selected={p.selected} onSelect={(d) => p.onSelect(d)} onFlyTo={p.onFlyTo} />;
  else if (p.tab === "heatwave") body = <HeatwavePanel b={p.b} selected={p.selected} onFlyTo={p.onFlyTo} />;
  else if (p.tab === "parks") body = <ParksPanel b={p.b} selected={p.selected} onFlyTo={p.onFlyTo} />;
  else if (p.tab === "plot") body = <CheckPlotPanel b={p.b} tool={p.tool} onTool={p.onTool} selections={p.selections} onCompareDistrict={p.onCompareDistrict} onClear={p.onClearSelections} />;
  else { const Panel = PANELS[p.tab as keyof typeof PANELS]; body = <Panel b={p.b} date={p.date} selected={p.selected} onSelect={(d) => p.onSelect(d)} onFlyTo={p.onFlyTo} />; }

  return (
    <div className="z-20 flex shrink-0">
      {/* rail */}
      <nav aria-label="Tasks" className="flex w-[72px] shrink-0 flex-col items-center border-r border-ink-200 bg-white pb-2">
        <div className="grid h-14 w-full place-items-center border-b border-ink-100" title="Centrum Heat">
          <div className="size-7 rounded-md" style={{ background: "conic-gradient(from 200deg, #fae892, #dd744f, #7f3b34, #fae892)" }} />
        </div>
        {group("home")}
        <div className="my-1 h-px w-8 bg-ink-200" />
        {group("act", "Act")}
        <div className="my-1 h-px w-8 bg-ink-200" />
        {group("evidence", "Evidence")}
        <div className="flex-1" />
        {group("ref")}
        <button type="button" onClick={() => p.onOpen(!p.open)} title={p.open ? "Hide the panel" : "Show the panel"} aria-label={p.open ? "Hide the panel" : "Show the panel"}
                className="mt-1 grid size-8 place-items-center rounded-lg text-ink-500 hover:bg-ink-100 hover:text-ink-900">{p.open ? Icon.collapse : Icon.expand}</button>
      </nav>

      {/* panel */}
      {p.open && (
        <aside className="flex w-[368px] shrink-0 flex-col border-r border-ink-200 bg-ink-50">
          <header className="border-b border-ink-200 px-5 pb-3 pt-3.5">
            <div className="flex items-center gap-2 text-[11px] text-ink-500">
              <span className="font-semibold tracking-tight text-ink-700">Centrum Heat</span>
              <span>·</span><span>Landsat 8/9 surface temperature</span>
              {p.b.meta.synthetic && <span className="ml-auto rounded bg-amber-100 px-1.5 py-0.5 text-[10.5px] font-semibold text-amber-900 ring-1 ring-amber-300">SYNTHETIC DATA</span>}
            </div>
            <h1 className="mt-2 text-[17px] font-semibold tracking-tight text-ink-900">{item.title}</h1>
            {item.user
              ? <p className="mt-0.5 text-[12px] leading-snug text-ink-600"><span className="text-ink-500">For</span> {item.user} <span className="text-ink-500">· decides</span> {item.decides}</p>
              : <p className="mt-0.5 text-[12px] leading-snug text-ink-500">{item.decides}</p>}
          </header>
          <div key={p.tab} className="flex-1 overflow-y-auto px-5 py-4">{body}</div>
          <footer className="flex items-center gap-2 border-t border-ink-200 px-5 py-2 text-[10.5px] text-ink-500">
            <span className={`size-1.5 rounded-full ${p.b.backend ? "bg-emerald-500" : "bg-amber-500"}`} />
            {p.b.backend ? "API connected" : "Static mode (API offline)"} · model: {p.health?.model.name ?? p.health?.model.kind ?? "precomputed"}
          </footer>
        </aside>
      )}
    </div>
  );
}
