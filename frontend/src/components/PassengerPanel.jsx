import React from "react";

export default function PassengerPanel({ report }) {
  if (!report) return <p className="p-3 text-xs text-slate-400">Enable Passenger schedules in Simulation Controls, then run the digital twin.</p>;
  return <section className="overflow-y-auto space-y-3 text-xs" aria-label="Passenger schedule verification">
    <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-amber-200">
      <strong>{report.coverage_status === "incomplete" ? "UNVERIFIED DEMO" : "DECLARED MODEL ONLY"}</strong>
      <p className="mt-1">{report.provenance?.corridor_id ? 'Synthetic timetable generated from passenger patterns and frozen before freight scheduling.' : report.provenance?.passenger_times_shifted === false ? 'Published times are unchanged. Model and source inconsistencies remain visible.' : 'Synthetic passenger scenario derived from published records. Timings are shifted to fit the assumed track capacity.'}</p>
      <p className="mt-1">Scenario clock: {report.epoch}</p>
    </div>
    <dl className="grid grid-cols-2 gap-2 rounded-lg bg-slate-950 p-3">
      <dt>Included movements</dt><dd>{report.included_movements_passed ? "Modeled checks passed" : "Conflicts or schedule errors"}</dd>
      <dt>Passenger services shown</dt><dd>{report.displayed_passenger_services}</dd>
      <dt>Forecast mode</dt><dd className="break-words">{report.forecast_status}</dd>
      <dt>Model</dt><dd>{report.model_version || "Timetable fallback"}</dd>
      <dt>Resource forecasts</dt><dd>{report.forecast_count}</dd>
      <dt>Unscheduled freight</dt><dd>{Object.keys(report.unscheduled_trains || {}).length}</dd>
      <dt>Schedule deviations</dt><dd>{report.schedule_deviations?.length || 0}</dd>
    </dl>
    <details className="rounded-lg border border-slate-700 p-3">
      <summary className="cursor-pointer font-semibold text-amber-200">Data coverage and assumptions ({report.gaps?.length || 0})</summary>
      <ul className="mt-2 list-disc space-y-2 pl-4 text-slate-300">{report.gaps?.map((gap,i)=><li key={i}>{gap}</li>)}</ul>
      {report.provenance?.synthetic_capacity_reconciliation && <p className="mt-2 text-amber-200">Synthetic baseline: maximum passenger origin shift {report.provenance.synthetic_capacity_reconciliation.max_origin_shift_hrs.toFixed(1)} h. This is not a historical replay.</p>}
    </details>
    <details className="rounded-lg border border-slate-700 p-3">
      <summary className="cursor-pointer">Section forecasts ({report.forecasts?.length || 0})</summary>
      <table className="mt-2 w-full text-[10px]"><thead><tr><th>Section</th><th>Horizon</th><th>Mean / upper delay</th></tr></thead>
        <tbody>{report.forecasts?.slice(0,30).map((f,i)=><tr key={i}><td>{f.resource_id}</td><td>{f.horizon_hrs*60}m</td><td>{(f.expected_delay_hrs*60).toFixed(1)} / {(f.upper_delay_hrs*60).toFixed(1)}m</td></tr>)}</tbody></table>
      <p className="mt-2 text-slate-400">First 30 shown. Full forecasts and movements are retained in the run response.</p>
    </details>
    <div className="space-y-2">{report.conflicts?.slice(0,20).map((c,i)=><div key={i} className="rounded border border-red-500/40 bg-red-950/30 p-2"><strong>{c.kind}</strong><p>{c.resource_id} · {c.time_hrs.toFixed(2)} h</p><p className="break-all">{c.trains.join(", ")}</p></div>)}</div>
    {Object.entries(report.unscheduled_trains || {}).map(([id,reason])=><p key={id} className="rounded bg-slate-950 p-2">{id}: {reason}. Cargo remains deferred.</p>)}
  </section>;
}
