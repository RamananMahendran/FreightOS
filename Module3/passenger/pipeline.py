"""Build a frozen passenger snapshot for CLI/API; keep hidden outcomes separate."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from .contracts import PassengerContext
from .network import build_network, freight_routes, SNAPSHOT
from .scenarios import dispatch_passengers, history
from .timetable import DATA, load_movements


@lru_cache(maxsize=4)
def _base(source_mtime,express_mtime,network_mtime):
    network=build_network()
    raw,manifest,gaps=load_movements(network)
    base,shifts=dispatch_passengers(raw,network[3])
    manifest["synthetic_capacity_reconciliation"]={"max_origin_shift_hrs":max(shifts.values(),default=0),
        "shifted_services":sum(v>1e-8 for v in shifts.values()),
        "services_starting_after_horizon":len({m.train_id for m in base if m.enter_hrs>=24}-{m.train_id for m in base if m.enter_hrs<24})}
    gaps.append("Published services are origin-delayed in a synthetic capacity-reconciled baseline; this is not the published timetable")
    return network,base,manifest,gaps


def build_context(trains,seed=7,use_model=True,cutoff=0.0,loco_type="WAG_9"):
    network,base,manifest,gaps=_base((DATA/"timetable.json").stat().st_mtime_ns,(DATA/"express_sample.json").stat().st_mtime_ns,SNAPSHOT.stat().st_mtime_ns)
    actual,shifts=dispatch_passengers(base,network[3],seed)
    observed_ids={m.train_id for m in actual if m.enter_hrs<=cutoff}
    known=[m.model_copy(update={"enter_hrs":m.enter_hrs+shifts[m.train_id],"exit_hrs":m.exit_hrs+shifts[m.train_id]})
           if m.train_id in observed_ids else m for m in base]
    routes=freight_routes(trains,network)
    # Conservative stop-to-stop section physics at an assumed 50 km/h; no line
    # identity or operating speed is inferred from the passenger timetable.
    from Module4.physics import build_profile
    from Module4.params import LOCOS
    resources={r.id:r for r in network[3]}
    for t in trains:
        for leg in routes[t["id"]]:
            profile=build_profile(resources[leg.resource_id].length_km*1000,50/3.6,
                                  t["max_capacity_tons"]*1.6*1000,LOCOS[loco_type],dt=1)
            leg.duration_hrs=profile.total_time_s/3600
    ctx=PassengerContext(resources=network[3],routes=routes,reservations=known,cutoff_hrs=cutoff,
                         gaps=gaps,provenance={**manifest,"scenario_seed":seed,"graph":"chennai-snapshot-resource-v1",
                         "freight_physics":"stop-to-stop sections; assumed 50 km/h; planned gross mass 1.6 x payload capacity"})
    if use_model:
        try:
            from .stgnn import predict
            obs=history(base,actual,[r.id for r in network[3]])
            ctx.forecasts,ctx.model_version=predict(obs,network[3],cutoff)
            ctx.forecast_status="stgnn_simulation"
        except (ImportError,OSError,ValueError,RuntimeError,KeyError) as exc:
            ctx.forecast_status=f"timetable_fallback: {type(exc).__name__}: {exc}"
    return ctx,actual


def solve_passenger(trains,cargos,segments,seed=7,use_model=True,cutoff=0.0,loco_type="WAG_9",iterations=35):
    from Module3.optimizer import FreightHeuristicSolverImproved
    ctx,actual=build_context(trains,seed,use_model,cutoff,loco_type)
    solver=FreightHeuristicSolverImproved(trains,cargos,segments,passenger_context=ctx,
        max_iterations=iterations,convergence_patience=8,population_size=16,seed=73,local_search_extra_samples=2)
    result=solver.solve()
    result["passenger_actual"]=[m.model_dump() for m in actual]
    return result
