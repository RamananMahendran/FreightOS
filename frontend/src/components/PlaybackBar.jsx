import React from "react";
import { Pause, Play, RotateCcw } from "lucide-react";

function formatSimTime(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  return `T+${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

const SPEEDS = [30, 60, 120, 300];

export default function PlaybackBar({
  simTime,
  minTime,
  maxTime,
  playing,
  speed,
  safetyEvents,
  onTogglePlay,
  onRestart,
  onSeek,
  onSpeedChange,
}) {
  const span = Math.max(maxTime - minTime, 1);

  return (
    <div className="pointer-events-auto flex flex-col gap-2 rounded-xl border border-slate-800/90 bg-slate-900/90 px-4 py-3 shadow-2xl backdrop-blur-md">
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onTogglePlay}
            className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500 text-slate-950 transition hover:bg-cyan-400"
            title={playing ? "Pause" : "Play"}
          >
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
          </button>
          <button
            type="button"
            onClick={onRestart}
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700 bg-slate-950 text-slate-300 transition hover:text-white"
            title="Restart"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="font-mono text-xs font-semibold text-cyan-300 min-w-[92px]">
          {formatSimTime(simTime)}
        </div>

        {/* Scrubber with red hazard markers */}
        <div className="relative flex-1 min-w-[200px]">
          <input
            id="sim-timeline-scrubber"
            name="sim_time"
            aria-label="Simulation timeline scrubber"
            type="range"
            min={minTime}
            max={maxTime}
            step={1}
            value={Math.min(Math.max(simTime, minTime), maxTime)}
            onChange={(e) => onSeek(Number(e.target.value))}
            className="w-full cursor-pointer accent-cyan-400"
          />
          {safetyEvents.map((ev) => {
            const pct = ((ev.t - minTime) / span) * 100;
            if (pct < 0 || pct > 100) return null;
            return (
              <span
                key={ev.id}
                title={`${ev.kind} @ ${formatSimTime(ev.t)}`}
                style={{ left: `${pct}%` }}
                className="pointer-events-none absolute top-1/2 h-3 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-red-500"
              />
            );
          })}
        </div>

        <div className="font-mono text-[11px] text-slate-400">
          {formatSimTime(maxTime)}
        </div>

        <div className="flex items-center gap-1 rounded-lg bg-slate-950 p-0.5 text-[11px]">
          {SPEEDS.map((spd) => (
            <button
              key={spd}
              type="button"
              onClick={() => onSpeedChange(spd)}
              className={`rounded-md px-2 py-1 font-mono transition ${
                speed === spd
                  ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {spd}x
            </button>
          ))}
        </div>
      </div>

      {/* State & Layer Legend */}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1 border-t border-slate-800/80 pt-2 text-[11px] text-slate-400">
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" /> Running
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-amber-500" /> Dwelling (Yard / Stall)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-yellow-400" /> Waiting at Siding
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-red-500" /> Headway / Safety Violation
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full border border-white bg-sky-500" /> Station / Yard
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full border border-purple-300 bg-purple-500" /> Siding
        </span>
      </div>
    </div>
  );
}
