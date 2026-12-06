import { useMemo } from "react";
import type { Bundle, HotspotProps } from "../lib/data";
import { fmt } from "../lib/colors";
import { Note } from "./ui";

export type RankedHotspot = HotspotProps & { ring: [number, number][]; center: [number, number] };

/** Persistent hotspots in the ML pipeline's hazard order (heat load = area x excess over the city median). */
export function useRankedHotspots(b: Bundle | null): RankedHotspot[] {
  return useMemo(() => {
    if (!b) return [];
    const rows = b.hotspots.features.map((f) => {
      const polys = f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates;
      const ring = polys.reduce((a, p) => (p[0].length > a[0].length ? p : a))[0] as [number, number][];
      return { ...f.properties, ring, center: [f.properties.lon, f.properties.lat] as [number, number] };
    });
    return rows.sort((a, c) => a.rank - c.rank);
  }, [b]);
}

const STATUS_STYLE: Record<RankedHotspot["status"], string> = {
  "ACT FIRST": "bg-violet-700 text-white",
  "REQUIRES SURVEY": "bg-amber-400 text-amber-950",
  MONITOR: "bg-ink-200 text-ink-800",
};

export function exportHotspotsCsv(rows: RankedHotspot[], synthetic: boolean) {
  const head = ["rank", "id", "status", "lat", "lon", "districts", "area_km2", "lst_core_mean_c", "anomaly_vs_city_c", "anomaly_vs_green_c", "heat_load_km2_c", "surface", "population", "ndvi", "priority", "recommended_measure"];
  const lines = rows.map((r) => [r.rank, r.id.toUpperCase(), r.status, r.center[1].toFixed(5), r.center[0].toFixed(5), r.districts.join("; "), r.area_km2, r.lst_core_mean, r.anomaly_urban, r.anomaly_green, r.heat_load.toFixed(3), r.surface, r.population, r.ndvi.toFixed(3), r.priority.toFixed(1), r.action_text ?? ""]);
  const csv = [`# Tashkent LST hotspot review queue${synthetic ? " (SYNTHETIC DEMO DATA)" : ""}`, head.join(","), ...lines.map((l) => l.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const a = document.createElement("a"); a.href = url; a.download = "hotspots_review_queue.csv"; a.click(); URL.revokeObjectURL(url);
}

export default function HotspotInspector({ b, rows, id, onGo, onClose, onCompare }: {
  b: Bundle; rows: RankedHotspot[]; id: string; onGo: (h: RankedHotspot) => void; onClose: () => void; onCompare: (h: RankedHotspot) => void;
}) {
  const h = rows.find((r) => r.id === id);
  if (!h) return null;
  const prev = rows[h.rank - 2], next = rows[h.rank];
  const totalArea = rows.reduce((s, r) => s + r.area_km2, 0);
  const counts = rows.reduce<Record<string, number>>((a, r) => ((a[r.status] = (a[r.status] ?? 0) + 1), a), {});
  return (
    <aside className="pointer-events-auto flex h-full w-[420px] flex-col overflow-hidden rounded-2xl bg-white/97 shadow-2xl ring-1 ring-black/5 backdrop-blur">
      <header className="flex items-center justify-between border-b border-ink-100 px-4 py-3">
        <div className="text-[11px] font-semibold uppercase tracking-[0.14em] text-ink-500">Hotspot inspector</div>
        <div className="flex items-center gap-1">
          <button disabled={!prev} onClick={() => prev && onGo(prev)} className="rounded-md px-2 py-1 text-[12px] text-ink-700 ring-1 ring-ink-200 hover:bg-ink-100 disabled:opacity-30">◀</button>
          <span className="w-16 text-center font-mono text-[11px] text-ink-500">{h.rank} / {rows.length}</span>
          <button disabled={!next} onClick={() => next && onGo(next)} className="rounded-md px-2 py-1 text-[12px] text-ink-700 ring-1 ring-ink-200 hover:bg-ink-100 disabled:opacity-30">▶</button>
          <button onClick={onClose} className="ml-1 rounded-md p-1.5 text-ink-500 hover:bg-ink-100" aria-label="Close">
            <svg width="14" height="14" viewBox="0 0 16 16" stroke="currentColor" strokeWidth="1.6"><path d="M4 4l8 8M12 4l-8 8" /></svg>
          </button>
        </div>
      </header>
      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        <div className="rounded-xl p-4 ring-2 ring-amber-400/80">
          <div className="flex items-baseline justify-between">
            <h2 className="font-mono text-xl font-semibold tracking-tight text-ink-900">ID: {h.id.toUpperCase()} · RANK #{h.rank}</h2>
          </div>
          <div className="mt-1 font-mono text-[12px] text-ink-500">Coords: {h.center[1].toFixed(4)}°N, {h.center[0].toFixed(4)}°E · {h.districts.join(", ")}</div>
          <div className="mt-3 grid grid-cols-3 gap-2 font-mono tabular-nums">
            <div><div className="text-[10px] uppercase tracking-wide text-ink-500">Mean LST</div><div className="text-lg text-heat-700">{fmt.c(h.lst_core_mean)}</div></div>
            <div><div className="text-[10px] uppercase tracking-wide text-ink-500">vs city</div><div className="text-lg text-ink-900">{fmt.dc(h.anomaly_urban)}</div></div>
            <div><div className="text-[10px] uppercase tracking-wide text-ink-500">vs green</div><div className="text-lg text-ink-900">{fmt.dc(h.anomaly_green)}</div></div>
          </div>
          <div className="mt-2 text-[12px] text-ink-600">{h.area_km2 < 0.1 ? `${(h.area_km2 * 100).toFixed(1)} ha` : fmt.km2(h.area_km2, 2)} · {h.surface.replace(/_/g, " ")} · {h.persistence} (hot on ≥ 75% of dates)</div>
          <span className={`mt-3 inline-block rounded-md px-3 py-1.5 text-[12px] font-bold tracking-wide ${STATUS_STYLE[h.status]}`}>{h.status}</span>
        </div>

        <table className="w-full text-[12px] tabular-nums">
          <tbody>
            {([
              ["Heat load (area × excess vs city)", `${h.heat_load.toFixed(2)} km²·°C`],
              ["People living in the zone", fmt.int(h.population)],
              ["Mean NDVI", h.ndvi.toFixed(2)],
              ["Mean priority score", `${h.priority.toFixed(0)}/100`],
              ["Surface type", h.surface.replace(/_/g, " ")],
            ] as const).map(([k, v]) => (
              <tr key={k} className="border-t border-ink-100"><td className="py-1.5 text-ink-600">{k}</td><td className="text-right font-mono text-ink-900">{v}</td></tr>
            ))}
          </tbody>
        </table>
        <Note>
          {h.status === "ACT FIRST" ? "Hot, people live here, and there is room for trees or green space: candidate for greening first." :
           h.status === "REQUIRES SURVEY" ? "Hot and populated but little open ground: survey for shade structures, cool roofs and pavements." :
           "Hot but few residents (often industrial or bare ground): monitor; cool roofs or paving changes if the land use changes."}
          {h.action_text ? ` Suggested measure: ${h.action_text}.` : ""}
        </Note>

        {h.levers && <Levers h={h} />}

        <div className="grid grid-cols-2 gap-2">
          <button onClick={() => onGo(h)} className="rounded-lg px-3 py-2 text-[12px] font-medium text-ink-800 ring-1 ring-ink-200 hover:bg-ink-100">Zoom to zone</button>
          <button onClick={() => onCompare(h)} className="rounded-lg px-3 py-2 text-[12px] font-medium text-indigo-700 ring-1 ring-indigo-200 hover:bg-indigo-50">+ Add to compare</button>
        </div>
        <button onClick={() => exportHotspotsCsv(rows, b.meta.synthetic)} className="w-full rounded-lg bg-blue-600 px-3 py-2.5 text-[13px] font-semibold text-white hover:bg-blue-700">EXPORT hotspots_review_queue.csv</button>
        <div className="font-mono text-[11px] text-ink-500">
          Totals: {rows.length} persistent zones · {fmt.km2(totalArea)} · {counts["ACT FIRST"] ?? 0} act first · {counts["REQUIRES SURVEY"] ?? 0} survey · {counts.MONITOR ?? 0} monitor
        </div>
      </div>
    </aside>
  );
}

/** Which fix would cool this zone most: +10 points of tree canopy, every roof coated, paving brightened (ML step 16). */
function Levers({ h }: { h: RankedHotspot }) {
  const l = h.levers!;
  const items: [string, string, number | null][] = [["trees", "Trees, +10 pts canopy", l.trees_c], ["cool roofs", "Cool roofs, all coated", l.roofs_c], ["cool paving", "Cool paving", l.paving_c]];
  const max = Math.max(0.1, ...items.map(([, , v]) => Math.abs(v ?? 0)));
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between">
        <div className="text-[12px] font-semibold text-ink-900">What would cool it most</div>
        <div className="text-[11px] text-ink-500">modelled surface cooling</div>
      </div>
      <div className="space-y-1.5">
        {items.map(([k, label, v]) => (
          <div key={k} className="grid grid-cols-[136px_1fr_52px] items-center gap-2 text-[12px]">
            <span className={l.first === k ? "font-semibold text-ink-900" : "text-ink-700"}>{label}</span>
            <span className="h-2 rounded-sm bg-ink-100"><span className="block h-2 rounded-sm" style={{ width: `${(Math.abs(v ?? 0) / max) * 100}%`, background: l.first === k ? "#0e7490" : "#a1a1aa" }} /></span>
            <span className="text-right font-mono tabular-nums text-ink-900">{v == null ? "–" : `${v.toFixed(1)}°`}</span>
          </div>
        ))}
      </div>
      <Note>
        {l.first === "trees" || l.first === "cool roofs" || l.first === "cool paving" ? <>First lever here: <b className="font-semibold">{l.first}</b>. </>
          : l.first.includes("airfield") ? <>Mostly airfield: no roof or planting target; heat safety for staff. </>
          : l.first.includes("construction") ? <>Mostly a construction site: set shade-tree and roof rules for what is being built. </> : <>{l.first}. </>}
        Roofs are {fmt.pct(l.roof_share ?? 0)} of the zone. Late-morning surface temperature of the whole zone; cool roofs and paving from an energy balance (roofs to albedo 0.6, paving to 0.3), trees from the model's canopy scenario. Roof coatings need no water; trees need irrigation and planting room.
      </Note>
    </div>
  );
}
