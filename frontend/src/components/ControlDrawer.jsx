import React from "react";
import { AlertTriangle, Cpu, PlayCircle, ShieldCheck, Wrench, Zap } from "lucide-react";

const LOCOS = [
  { id: "WAG_9", label: "WAG-9 (4.5 MW Electric)" },
  { id: "WAG_12B", label: "WAG-12B (9.0 MW Heavy Haul)" },
  { id: "WDG_4D", label: "WDG-4D (3.09 MW traction input)" },
];

export default function ControlDrawer({
  params,
  onChange,
  onRun,
  loading,
  mode,
  onModeChange,
  summary,
}) {
  const update = (patch) => onChange({ ...params, ...patch });

  return (
    <aside className="pointer-events-auto flex w-80 flex-col gap-3 rounded-xl border border-slate-800/90 bg-slate-900/88 p-4 shadow-2xl backdrop-blur-md">
      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 text-cyan-400" />
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Simulation Controls
          </h2>
        </div>
        <div className="flex rounded-lg bg-slate-950 p-0.5 text-[11px]">
          <button
            type="button"
            onClick={() => onModeChange("stream")}
            className={`rounded-md px-2 py-1 font-medium transition ${
              mode === "stream"
                ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            WS Stream
          </button>
          <button
            type="button"
            onClick={() => onModeChange("replay")}
            className={`rounded-md px-2 py-1 font-medium transition ${
              mode === "replay"
                ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            REST Replay
          </button>
        </div>
      </div>

      {/* Cargo / Fleet Size */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-400">Demand Window</span>
          <span className="font-mono text-slate-200">{params.n_cargos} cargos</span>
        </div>
        <div className="grid grid-cols-3 gap-1.5">
          {[30, 60, 112].map((n) => (
            <button
              key={n}
              type="button"
              onClick={() => update({ n_cargos: n })}
              className={`rounded-lg border py-1 text-xs font-medium transition ${
                params.n_cargos === n
                  ? "border-cyan-500/60 bg-cyan-500/15 text-cyan-300"
                  : "border-slate-800 bg-slate-950/60 text-slate-400 hover:text-slate-200"
              }`}
            >
              {n} units
            </button>
          ))}
        </div>
      </div>

      {/* Locomotive Class */}
      <div className="space-y-1.5">
        <label htmlFor="loco-select" className="text-xs text-slate-400">
          Locomotive Traction Model
        </label>
        <select
          id="loco-select"
          name="loco_type"
          value={params.loco_type}
          onChange={(e) => update({ loco_type: e.target.value })}
          className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
        >
          {LOCOS.map((l) => (
            <option key={l.id} value={l.id}>
              {l.label}
            </option>
          ))}
        </select>
      </div>

      {/* Toggles */}
      <div className="space-y-2 pt-1">
        <label className="flex cursor-pointer items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/50 px-3 py-2 text-xs">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <div>
              <div className="font-medium text-slate-200">V2V Moving-Block</div>
              <div className="text-[10px] text-slate-400">
                {params.mitigated ? "Mitigated dynamic braking" : "Unmitigated (raw hazards)"}
              </div>
            </div>
          </div>
          <input
            type="checkbox"
            checked={params.mitigated}
            onChange={(e) => update({ mitigated: e.target.checked })}
            className="h-4 w-4 accent-cyan-400"
          />
        </label>

        <label className="flex cursor-pointer items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/50 px-3 py-2 text-xs">
          <div className="flex items-center gap-2">
            <Wrench className="h-4 w-4 text-amber-400" />
            <div>
              <div className="font-medium text-slate-200">Yard Loading & Dwell</div>
              <div className="text-[10px] text-slate-400">SimPy slot queue + crew dwell</div>
            </div>
          </div>
          <input
            type="checkbox"
            checked={params.simulate_yard}
            onChange={(e) => update({ simulate_yard: e.target.checked })}
            className="h-4 w-4 accent-cyan-400"
          />
        </label>

        <label className="flex cursor-pointer items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/50 px-3 py-2 text-xs">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-rose-400" />
            <div>
              <div className="font-medium text-slate-200">Inject Mid-Line Breakdown</div>
              <div className="text-[10px] text-slate-400">75m stall @ km 30 on lead train</div>
            </div>
          </div>
          <input
            type="checkbox"
            checked={params.inject_breakdown}
            onChange={(e) => update({ inject_breakdown: e.target.checked })}
            className="h-4 w-4 accent-rose-500"
          />
        </label>

        <label className="flex cursor-pointer items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/50 px-3 py-2 text-xs">
          <div className="flex items-center gap-2">
            <Zap className="h-4 w-4 text-red-400" />
            <div>
              <div className="font-medium text-slate-200">30s Headway Stress</div>
              <div className="text-[10px] text-slate-400">Force tight dispatch clearance</div>
            </div>
          </div>
          <input
            type="checkbox"
            checked={params.force_headway_s === 30}
            onChange={(e) =>
              update({ force_headway_s: e.target.checked ? 30 : null })
            }
            className="h-4 w-4 accent-red-500"
          />
        </label>
      </div>

      <label className="flex items-center justify-between rounded-lg border border-amber-500/30 bg-slate-950/50 p-3 text-xs">
        <span>Passenger schedules <small className="block text-amber-300">Historical data · unverified simulation</small></span>
        <input type="checkbox" aria-label="Passenger schedules" checked={!!params.passenger_aware} onChange={e => update({passenger_aware:e.target.checked})} />
      </label>
      {params.passenger_aware && <label className="flex items-center justify-between text-xs text-slate-300">
        Use ST-GNN delay forecasts
        <input type="checkbox" aria-label="Use ST-GNN delay forecasts" checked={params.use_stgnn !== false} onChange={e => update({use_stgnn:e.target.checked})} />
      </label>}
      <button
        type="button"
        disabled={loading}
        onClick={onRun}
        className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-3 py-2 text-xs font-semibold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:bg-cyan-400 disabled:opacity-50"
      >
        <PlayCircle className="h-4 w-4" />
        {loading ? "Running SimPy + Mesa..." : "Run Digital Twin"}
      </button>

      {summary && (
        <div className="grid grid-cols-2 gap-2 border-t border-slate-800 pt-2.5 text-[11px]">
          <div className="rounded-lg bg-slate-950/70 px-2.5 py-1.5">
            <div className="text-slate-400">Tier 1 / Tier 2</div>
            <div className="font-mono font-semibold text-slate-200">
              {summary.tier1_elapsed_ms ?? "-"} ms / {summary.tier2_elapsed_ms ?? "-"} ms
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/70 px-2.5 py-1.5">
            <div className="text-slate-400">Max V2V Delay</div>
            <div className="font-mono font-semibold text-slate-200">
              {summary.max_intervention_delay_s ?? 0} s
            </div>
          </div>
        </div>
      )}
    </aside>
  );
}
