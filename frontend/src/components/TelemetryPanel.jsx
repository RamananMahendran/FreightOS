import React from "react";
import { AlertOctagon, TrainFront } from "lucide-react";

const STATE_BADGE = {
  running: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
  dwelling: "bg-amber-500/20 text-amber-300 border-amber-500/40",
  waiting_siding: "bg-yellow-500/20 text-yellow-300 border-yellow-500/40",
  arrived: "bg-slate-700/40 text-slate-300 border-slate-600/40",
  scheduled: "bg-slate-800/60 text-slate-400 border-slate-700/50",
};

export default function TelemetryPanel({
  liveEvents,
  safetyEvents,
  selectedTrainId,
  onSelectTrain,
  onJumpToHazard,
}) {
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      {/* Safety Alerts Section */}
      <div className="space-y-2 border-b border-slate-800 pb-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <AlertOctagon
              className={`h-4 w-4 ${
                safetyEvents.length > 0 ? "text-red-400" : "text-emerald-400"
              }`}
            />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Headway & Safety Alerts
            </h2>
          </div>
          <span
            className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold ${
              safetyEvents.length > 0
                ? "bg-red-500/20 text-red-300 border border-red-500/40"
                : "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
            }`}
          >
            {safetyEvents.length}
          </span>
        </div>

        {safetyEvents.length === 0 ? (
          <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 px-3 py-2 text-[11px] text-emerald-300/90">
            All moving-block and static headway envelopes clear.
          </div>
        ) : (
          <div className="max-h-36 space-y-1.5 overflow-y-auto pr-1">
            {safetyEvents.map((ev) => (
              <button
                key={ev.id}
                type="button"
                onClick={() => onJumpToHazard(ev)}
                className="w-full rounded-lg border border-red-500/40 bg-red-950/40 px-2.5 py-2 text-left transition hover:bg-red-900/50"
              >
                <div className="flex items-center justify-between text-[11px] font-semibold text-red-300">
                  <span>{ev.kind}</span>
                  <span className="font-mono">T+{ev.t_hrs.toFixed(2)}h</span>
                </div>
                <div className="mt-0.5 text-[11px] text-slate-200">
                  {ev.trains.join(" → ")}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  {ev.location} • gap {ev.gap_m}m / req {ev.required_m}m
                </div>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Live Train Telemetry Table */}
      <div className="flex min-h-0 flex-1 flex-col gap-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <TrainFront className="h-4 w-4 text-cyan-400" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Live Fleet Telemetry ({liveEvents.length})
            </h2>
          </div>
        </div>

        <div className="flex-1 space-y-1.5 overflow-y-auto pr-1">
          {liveEvents.map((ev) => {
            const selected = ev.train_id === selectedTrainId;
            return (
              <button
                key={ev.train_id}
                type="button"
                onClick={() => onSelectTrain(ev.train_id, ev)}
                className={`w-full rounded-lg border px-3 py-2 text-left transition ${
                  ev.violation
                    ? "border-red-500/60 bg-red-950/35"
                    : selected
                    ? "border-cyan-400/70 bg-cyan-950/30"
                    : "border-slate-800/80 bg-slate-950/60 hover:border-slate-700"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-semibold text-slate-100">
                    {ev.train_id}
                  </span>
                  <span
                    className={`rounded border px-1.5 py-0.5 text-[10px] font-medium uppercase ${
                      ev.violation
                        ? "border-red-500/60 bg-red-500/20 text-red-300"
                        : STATE_BADGE[ev.state] || STATE_BADGE.scheduled
                    }`}
                  >
                    {ev.violation ? ev.violation_kind : ev.state.replace("_", " ")}
                  </span>
                </div>
                <div className="mt-1 flex items-center justify-between text-[11px] text-slate-400">
                  <span>{ev.segment_id}</span>
                  <span className="font-mono text-slate-200">
                    {ev.speed.toFixed(1)} km/h • {ev.position_km.toFixed(1)} km
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
