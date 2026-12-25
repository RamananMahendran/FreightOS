"""Dashboard adapter for configured, frozen synthetic corridor experiments."""
import json
from functools import lru_cache
from threading import Lock
from fastapi import HTTPException
from Module3.passenger.registry import configuration,output_directory,REGISTRY
from Module3.passenger.contracts import Resource
from Module3.passenger.synthetic_evaluation import run_case

_solve_lock=Lock()  # GA uses process-global random seeds; serialize paired runs.


@lru_cache(maxsize=32)
def _pair(corridor_id,scenario_id,stamp):
    root=output_directory(corridor_id)
    network=json.loads((root/'network.json').read_text())
    resources=[Resource.model_validate(r) for r in network['resources']]
    days=json.loads((root/'scenarios.json').read_text())
    day=next((d for d in days if d['id']==scenario_id and d['split'] in ('test','stress_test')),None)
    if day is None:raise ValueError('Select an available held-out benchmark scenario')
    result={}
    with _solve_lock:
        modes=['timetable','stgnn'] if (root/'stgnn.pt').exists() else ['timetable']
        for mode in modes:
            result[mode]=run_case(day,resources,mode,73,16,corridor_id)
    return result


def paired_plans(corridor_id,scenario_id,use_stgnn):
    try:
        config=configuration(corridor_id);root=output_directory(corridor_id)
        if use_stgnn and not (root/'stgnn.pt').exists():
            raise HTTPException(422,'No trained ST-GNN for this corridor. Turn off ST-GNN or train its own corridor pack.')
        files=['network.json','scenarios.json']+(['stgnn.pt'] if (root/'stgnn.pt').exists() else [])
        stamp=(REGISTRY.stat().st_mtime_ns,*((root/f).stat().st_mtime_ns for f in files))
        paired=_pair(corridor_id,scenario_id,stamp)
    except (OSError,ValueError,KeyError,RuntimeError) as exc:
        raise HTTPException(422,f'Benchmark unavailable: {exc}') from exc
    selected='stgnn' if use_stgnn else 'timetable'
    comparison={'corridor_id':corridor_id,'corridor_name':config['name'],'scenario_id':scenario_id,
        'selected_mode':selected,'synthetic_only':True,'pattern_basis':config['pattern_basis'],
        'settings':'Matched scenario; 12 freight jobs; WAG-9; no yard dwell or mitigation; population 16; 16 iterations; GA seed 73',
        'arms':{mode:row for mode,(row,_,_) in paired.items()},
        'model_available':'stgnn' in paired,
        'metric_note':'Conflict-free tons exclude cargo on any freight train with a modeled conflict. This is not dispatch approval.'}
    _,plan,_=paired[selected]
    return plan.model_copy(deep=True),comparison
