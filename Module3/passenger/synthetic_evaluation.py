"""Matched-budget GA benchmark; actual passenger outcomes only reach verifier."""
import json
from pathlib import Path
import time
import numpy as np
from .contracts import Resource,RouteLeg,Movement,PassengerContext
from .corridor import DIRECTORY,digest
from .synthetic_corridor import OUTPUT,fingerprint
from .synthetic_training import predict


def workload(resources,cutoff,corridor_id='walajabad_palur'):
    from .registry import configuration
    config=configuration(corridor_id)
    segment_id='SYN_WJ_PALR' if corridor_id=='walajabad_palur' else 'SYN_'+corridor_id
    from Module4.physics import build_profile
    from Module4.params import LOCOS
    trains=[];cargos=[];routes={}
    durations={r.id:build_profile(r.length_km*1000,50/3.6,800*1.6*1000,LOCOS['WAG_9']).total_time_s/3600 for r in resources}
    for i in range(12):
        origin,destination=(config['origin'],config['destination']) if i%2==0 else (config['destination'],config['origin'])
        tid=f'SYN_F_{i+1:02d}'
        trains.append(dict(id=tid,origin=origin,destination=destination,ready_time_hrs=cutoff+(i//2)*.12,
            max_capacity_tons=800,priority=1,segment_id=segment_id))
        cargos.append(dict(id=f'SYN_C_{i+1:02d}',origin=origin,destination=destination,weight=600,
            priority=1,due_date_offset_hrs=cutoff+2+(i//2)*.1))
        route=resources if i%2==0 else list(reversed(resources))
        routes[tid]=[RouteLeg(resource_id=r.id,duration_hrs=durations[r.id],direction=1 if i%2==0 else -1) for r in route]
    segments=[dict(id=segment_id,distance_km=sum(r.length_km for r in resources),speed_limit_kmh=50,
        safe_headway_hrs=.04,traversing_time_hrs=sum(durations.values()))]
    return trains,cargos,routes,segments


def run_case(day,resources,mode,ga_seed,iterations=16,corridor_id='walajabad_palur'):
    from .registry import configuration,output_directory
    config=configuration(corridor_id)
    from Module3.optimizer import FreightHeuristicSolverImproved
    from Module4.adapters import plan_from_solver_result
    from Module4.cosim import simulate_plan
    from Module4.resource_validation import verify_run
    cutoff=8. if day['id']%2==0 else 16.
    planned=[Movement.model_validate(m) for m in day['timetable']['movements']]
    actual=[Movement.model_validate(m) for m in day['actual']]
    trains,cargos,routes,segments=workload(resources,cutoff,corridor_id)
    started=time.perf_counter()
    forecasts=predict(planned,actual,resources,cutoff,output_directory(corridor_id)/'stgnn.pt') if mode=='stgnn' else []
    inference_s=time.perf_counter()-started
    ctx=PassengerContext(resources=resources,routes=routes,reservations=planned,forecasts=forecasts,
        epoch='2026-12-21T00:00:00+05:30',cutoff_hrs=cutoff,horizon_hrs=cutoff+4,
        gaps=['Synthetic passenger benchmark, not operational traffic',
              'Observation cells do not certify signals, station routes or holding loops',
              'Unresolved special services are excluded; synthetic count covers known source patterns only'],
        provenance={'scenario_type':'synthetic_wj_palr_benchmark' if corridor_id=='walajabad_palur' else 'synthetic_corridor_benchmark','scenario_id':day['id'],'split':day['split'],
            'corridor_id':corridor_id,'corridor_name':config['name'],'pattern_basis':config['pattern_basis'],
            'station_names':{config['origin']:config['origin_name'],config['destination']:config['destination_name']},
            'timetable_seed':day['timetable']['seed'],'passenger_delay_seed':day['delay_scenario']['seed'],
            'network_source':config.get('network_source','configured_corridor_pack' if 'input_network' in config else 'postgresql_apache_age_export'),'fallback_used':False,
            'resource_fingerprint':fingerprint(resources),'passenger_timetable_frozen_before_GA':True,
            'passenger_source_patterns':config['pattern_basis'],
            'forecast_target':'maximum future passage clearance delay','benchmark_cutoff_hrs':cutoff,
            'observations':'model sees completed passenger passages only; timetable baseline uses the frozen schedule'},
        forecast_status='synthetic_corridor_stgnn' if forecasts else 'synthetic_corridor_timetable',
        model_version=('synthetic-wj-palr-stgnn-v1' if corridor_id=='walajabad_palur' else f'synthetic-{corridor_id}-stgnn-v1') if forecasts else None)
    solver=FreightHeuristicSolverImproved(trains,cargos,segments,passenger_context=ctx,seed=ga_seed,
        max_iterations=iterations,population_size=16,convergence_patience=iterations+1,local_search_extra_samples=2)
    started=time.perf_counter();result=solver.solve();elapsed=time.perf_counter()-started
    # Future scenario realization is attached only after optimization finishes.
    result['passenger_actual']=[m.model_dump() for m in actual]
    plan=plan_from_solver_result(result,trains,cargos,segments)
    run=simulate_plan(plan);report=verify_run(plan,run)
    freight_conflicts=[c for c in report['conflicts'] if c['kind']!='PASSENGER_INPUT_CONFLICT']
    conflicted={tid for c in freight_conflicts for tid in c['trains'] if tid.startswith('SYN_F_')}
    ready={t['id']:t['ready_time_hrs'] for t in trains}
    shipped=[c for c in plan.cargos if plan.allocation.get(c.id)]
    waits=[(rows[0].enter_hrs-ready[tid])*60 for tid,rows in plan.resource_schedule.items()]
    lateness=[max(0,run.trains[plan.allocation[c.id]].arrive_hrs-c.due_date_offset_hrs)*60 for c in shipped]
    row={'scenario_id':day['id'],'family':day['split'],'mode':mode,'ga_seed':ga_seed,'cutoff_hrs':cutoff,
        'iterations':result['iterations_completed'],'scheduled_trains':len(run.trains),'deferred_trains':len(plan.unscheduled_trains),
        'planned_shipped_tons':sum(c.weight for c in shipped),
        'conflict_free_shipped_tons':sum(c.weight for c in shipped if plan.allocation[c.id] not in conflicted),
        'freight_conflict_events':len(freight_conflicts),'conflicted_freight_trains':len(conflicted),
        'passenger_input_conflicts':len(report['conflicts'])-len(freight_conflicts),
        'submitted_errors':len(report['submitted_errors']),'schedule_deviations':len(report['schedule_deviations']),
        'mean_wait_minutes':float(np.mean(waits)) if waits else None,
        'total_wait_minutes':sum(waits),'mean_tardiness_minutes':float(np.mean(lateness)) if lateness else None,
        'optimizer_seconds':elapsed,'inference_seconds':inference_s,
        'included_movements_passed':report['included_movements_passed'],
        'passenger_snapshot_identical':plan.passenger_context.reservations==planned,
        'forecast_buffers_minutes':[f.upper_delay_hrs*60 for f in forecasts]}
    return row,plan,report


def evaluate(iterations=16,corridor_id='walajabad_palur'):
    from .registry import output_directory
    output=output_directory(corridor_id)
    from Module4.resource_validation import conflicts,verify_run
    from Module4.adapters import save_plan,load_plan
    from Module4.cosim import simulate_plan
    audit_hashes={str(p.relative_to(DIRECTORY)):digest(p) for p in DIRECTORY.rglob('*') if p.is_file()}
    network=json.loads((output/'network.json').read_text())
    resources=[Resource.model_validate(r) for r in network['resources']]
    days=json.loads((output/'scenarios.json').read_text())
    # Validate every generated baseline and realized passenger schedule independently.
    for day in days:
        for rows in (day['timetable']['movements'],day['actual']):
            if conflicts([Movement.model_validate(m) for m in rows],resources):
                raise ValueError(f'Passenger scenario {day["id"]} is infeasible')
    rows=[]
    for day in [d for d in days if d['split'] in ('test','stress_test')]:
        for ga_seed in (73,97):
            for mode in ('timetable','stgnn'):
                row,plan,report=run_case(day,resources,mode,ga_seed,iterations,corridor_id)
                rows.append(row)
                if day['id']==48 and ga_seed==73:
                    path=output/f'example_{mode}_plan.json';save_plan(plan,path)
                    replay=load_plan(path)
                    assert verify_run(replay,simulate_plan(replay))==report
                    (output/f'example_{mode}_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(f"Evaluated scenario {day['id']} ({day['split']})",flush=True)
    summary={}
    numeric=('planned_shipped_tons','conflict_free_shipped_tons','conflicted_freight_trains','freight_conflict_events',
             'deferred_trains','total_wait_minutes','mean_wait_minutes','mean_tardiness_minutes','optimizer_seconds')
    for family in ('test','stress_test'):
        selected=[r for r in rows if r['family']==family]
        arms={mode:{key:float(np.mean([r[key] for r in selected if r['mode']==mode and r[key] is not None])) for key in numeric}
              for mode in ('timetable','stgnn')}
        for mode in arms:
            cases=[r for r in selected if r['mode']==mode]
            arms[mode]['conflict_free_run_fraction']=sum(r['included_movements_passed'] for r in cases)/len(cases)
        # Bootstrap paired day-level differences, averaging GA seeds within each
        # day so repeated seeds/windows are not treated as independent days.
        diffs={}
        ids=sorted({r['scenario_id'] for r in selected})
        for key in numeric[:6]:
            per_day=np.array([np.mean([r[key] for r in selected if r['scenario_id']==i and r['mode']=='stgnn'])-
                              np.mean([r[key] for r in selected if r['scenario_id']==i and r['mode']=='timetable']) for i in ids])
            rng=np.random.default_rng(73)
            boot=np.mean(rng.choice(per_day,size=(2000,len(per_day)),replace=True),axis=1)
            diffs[key]={'stgnn_minus_timetable_mean':float(per_day.mean()),'paired_day_bootstrap_95_interval':np.quantile(boot,[.025,.975]).tolist()}
        summary[family]={'scenario_days':len(ids),'runs_per_arm':len(selected)//2,'arms':arms,'paired_differences':diffs}
    after={str(p.relative_to(DIRECTORY)):digest(p) for p in DIRECTORY.rglob('*') if p.is_file()}
    assert after==audit_hashes,'Published audit changed during synthetic evaluation'
    report={'label':'SYNTHETIC BENCHMARK ONLY','budget':{'iterations':iterations,'population':16,'GA_seeds':[73,97]},
        'decisions':'One frozen four-hour freight schedule at 08:00 or 16:00; no replanning during verification',
        'comparison':'Timetable-only GA versus ST-GNN upper-delay buffered GA; identical passenger outcomes and freight workload',
        'metric_note':'Conflict-free shipped tons excludes cargo on any conflicting freight train. It is a modeled outcome, not real dispatch throughput.',
        'baseline_passenger_scenarios_verified':len(days),'saved_plan_replay_equal':True,
        'published_audit_unchanged':True,'published_audit_hashes':audit_hashes,'summary':summary,'runs':rows}
    report['corridor_id']=corridor_id
    (output/'evaluation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--iterations',type=int,default=16)
    parser.add_argument('--corridor',default='walajabad_palur')
    args=parser.parse_args();evaluate(args.iterations,args.corridor)
