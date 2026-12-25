import React from 'react';

export default function BenchmarkPanel({benchmark, loading, onReplay}) {
  if (!benchmark) return <p className="p-3 text-xs text-slate-400">Choose a synthetic corridor in Simulation Controls, then run to compare identical passenger scenarios with and without ST-GNN.</p>;
  const metrics=[['conflicted_freight_trains','Freight trains with conflicts'],['freight_conflict_events','Conflict events'],
    ['deferred_trains','Deferred freight trains'],['planned_shipped_tons','Planned cargo (t)'],
    ['conflict_free_shipped_tons','Conflict-free cargo (t)'],['mean_wait_minutes','Mean scheduled wait (min)']];
  return <section className="space-y-3 overflow-y-auto text-xs" aria-label="Benchmark comparison">
    <div className="rounded-lg border border-violet-500/40 bg-violet-500/10 p-3">
      <h3 className="font-semibold text-violet-200">{benchmark.corridor_name}</h3>
      <p className="mt-1 text-slate-300">Scenario {benchmark.scenario_id} · {benchmark.arms.timetable.family === 'stress_test' ? 'Severe disruption' : 'Ordinary delays'}</p>
      <p className="mt-1 text-amber-200">Synthetic experiment — unverified for operations</p>
    </div>
    <p className="text-slate-300">Playing: <strong>{benchmark.selected_mode === 'stgnn' ? 'ST-GNN-assisted GA' : 'Timetable-only GA'}</strong></p>
    <table className="w-full text-left text-[11px]"><thead><tr className="border-b border-slate-700 text-slate-400"><th className="py-2">This scenario</th><th>Timetable</th><th>ST-GNN</th></tr></thead>
      <tbody>{metrics.map(([key,label]) => <tr key={key} className="border-b border-slate-800"><th className="py-2 pr-2 font-normal text-slate-300">{label}</th>
        {['timetable','stgnn'].map(mode => <td key={mode} className="font-mono text-slate-100">{benchmark.arms[mode]?.[key] == null ? '—' : Number(benchmark.arms[mode][key]).toLocaleString(undefined,{maximumFractionDigits:1})}</td>)}</tr>)}</tbody>
    </table>
    <div className="grid grid-cols-2 gap-2">{['timetable','stgnn'].map(mode => <button key={mode} type="button" disabled={loading || !benchmark.arms[mode]} onClick={() => onReplay(mode)}
      className={`rounded border p-2 disabled:opacity-40 ${benchmark.selected_mode===mode ? 'border-cyan-400 bg-cyan-500/15 text-cyan-200' : 'border-slate-700 text-slate-300'}`}>
      Replay {mode==='stgnn' ? 'ST-GNN' : 'timetable'}</button>)}</div>
    <p className="text-slate-400">{benchmark.metric_note}</p>
    <p className="text-slate-400">Deferred trains do not appear as moving freight. Lower conflict counts can reflect fewer dispatched trains.</p>
    <details className="rounded border border-slate-700 p-2 text-slate-400"><summary>Experiment settings and source</summary><p className="mt-2">{benchmark.settings}</p><p className="mt-2">{benchmark.pattern_basis}</p></details>
    <p className="text-violet-300">Purple: passengers · Cyan/green: freight · Red: modeled conflict</p>
  </section>;
}
