"""Physically bounded replay of a submitted section schedule.

Each declared section is conservatively traversed stop-to-stop at <=50 km/h.
Faster feasible profiles may be slowed to the submitted duration. A physically
impossible slot runs late and is exposed by the independent verifier.
"""
import numpy as np
from .physics import Phase, SpeedProfile, build_profile


def scheduled_profile(plan,tid,mass_kg,loco,dt=1):
    resources={r.id:r for r in plan.passenger_context.resources}
    schedule=plan.resource_schedule[tid]
    depart=schedule[0].enter_hrs*3600
    phases=[]; elapsed=0.0; position=0.0; peak=0.0; movements=[]
    for m in schedule:
        resource=resources[m.resource_id]
        duration=(m.exit_hrs-m.enter_hrs)*3600
        if resource.kind=="holding":
            movements.append((m,elapsed,elapsed+duration))
            phases.append(Phase("stall",elapsed,elapsed+duration,position,position,0,0))
            elapsed+=duration
            continue
        physical=build_profile(resource.length_km*1000,50/3.6,mass_kg,loco,dt=dt)
        factor=max(1,duration/physical.total_time_s)
        # Include phase boundaries so extrema and stopping times are retained.
        ts=np.unique(np.r_[np.arange(0,physical.total_time_s,max(dt,2)),physical.total_time_s,
                           [ph.t0 for ph in physical.phases],[ph.t1 for ph in physical.phases]])
        xs=physical.positions(ts)+position
        vs=physical.speeds(ts)/factor
        end=elapsed+physical.total_time_s*factor
        phases.append(Phase("track",elapsed,end,position,position+physical.length_m,0,0,
                            _ts=ts*factor,_xs=xs,_vs=vs))
        movements.append((m,elapsed,end))
        position+=physical.length_m;elapsed=end;peak=max(peak,float(vs.max()))
    result=SpeedProfile(position,phases,peak)
    result.resource_movements=movements
    return result
