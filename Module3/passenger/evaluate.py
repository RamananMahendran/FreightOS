"""Repeatable, matched-budget GA comparison on held-out passenger scenarios."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from Module3.run_module3 import fetch_actual_cargos_from_module2, provision_fleet_for_corridors, build_track_infrastructure
from Module3.passenger.pipeline import solve_passenger
from Module3.passenger.timetable import DATA
from Module4.adapters import plan_from_solver_result, save_plan, load_plan
from Module4.cosim import simulate_plan
from Module4.resource_validation import verify_run


def evaluate(seeds=(25,26,27), iterations=8, n_cargos=30):
    cargos=fetch_actual_cargos_from_module2()[:n_cargos]
    trains=provision_fleet_for_corridors(cargos)
    segments=build_track_infrastructure(trains)
    rows=[]
    for seed in seeds:
        for enabled in (False,True):
            started=perf_counter()
            result=solve_passenger(trains,cargos,segments,seed=seed,use_model=enabled,iterations=iterations)
            plan=plan_from_solver_result(result,trains,cargos,segments)
            run=simulate_plan(plan)
            report=verify_run(plan,run)
            rows.append(dict(seed=seed,stgnn=enabled,scheduled_trains=len(run.trains),
                deferred_trains=len(plan.unscheduled_trains),
                shipped_tons=sum(c.weight for c in plan.cargos if plan.allocation.get(c.id)),
                conflicts=len(report['conflicts']),submitted_errors=len(report['submitted_errors']),
                schedule_deviations=len(report['schedule_deviations']),
                forecast_status=report['forecast_status'],elapsed_s=round(perf_counter()-started,3)))
            if enabled and seed==seeds[0]:
                path=DATA/'evaluation_plan.json'
                save_plan(plan,path)
                replay=load_plan(path)
                assert verify_run(replay,simulate_plan(replay))==report
            print(json.dumps(rows[-1]),flush=True)
    output=dict(scope='Unverified synthetic demo; incomplete passenger and physical track coverage',
        iterations=iterations,ga_seed=73,n_cargos=n_cargos,scenario_seeds=list(seeds),
        note='Paired ordinary-delay scenarios, distinct from the severe-disruption forecast test family. No operational safety or model superiority claim.',results=rows)
    (DATA/'evaluation_report.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--iterations',type=int,default=8)
    parser.add_argument('--n-cargos',type=int,default=30)
    args=parser.parse_args()
    evaluate(iterations=args.iterations,n_cargos=args.n_cargos)
