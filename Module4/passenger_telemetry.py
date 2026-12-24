"""Expose immutable passenger scenarios and their independently checked conflicts."""
from collections import defaultdict
import numpy as np


def add_passenger_payload(payload,plan,report):
    ctx=plan.passenger_context
    resources={r.id:r for r in ctx.resources}
    payload["passenger"]=report
    payload["summary"].update({"passenger_aware":True,"coverage_status":report["coverage_status"],
        "forecast_status":report["forecast_status"],"resource_conflicts":len(report["conflicts"]),
        "unscheduled_trains":len(plan.unscheduled_trains),"deferred_cargo_tons":sum(c.weight for c in plan.cargos if plan.allocation.get(c.id) is None),
        "passenger_services":len({m["train_id"] for m in report["passenger_movements"]}),
        "passenger_gap_count":len(ctx.gaps),"scenario_epoch":ctx.epoch})
    groups=defaultdict(list)
    envelopes=set(ctx.provenance.get('nonstop_envelope_train_ids',[]))
    report['conservative_envelope_train_ids']=sorted(envelopes)
    for m in report["passenger_movements"]:
        # Occupancy uncertainty is a reservation window, not an observed path.
        # Do not animate an envelope as a precisely timed passenger journey.
        if m['train_id'] in envelopes: continue
        if m["exit_hrs"]<0 or m["enter_hrs"]>ctx.horizon_hrs: continue
        groups[m["train_id"]].append(m)
    # Expand a no-freight/partial-dispatch replay to show the passenger scenario.
    tmin=min(payload["time_range"]["min_s"],ctx.cutoff_hrs*3600)
    tmax=max(payload["time_range"]["max_s"],ctx.horizon_hrs*3600)
    existing={f["t"]:f for f in payload["frames"]}
    dt=max(payload["time_range"]["dt_s"],(tmax-tmin)/600)
    for t in np.arange(tmin,tmax+1,dt):
        existing.setdefault(round(float(t),2),{"t":round(float(t),2),"events":[]})
    # Existing freight frames remain exact; additional frames carry their nearest
    # preceding freight state, preserving playback instead of making trains vanish.
    previous=[]
    for frame in sorted(existing.values(),key=lambda f:f["t"]):
        if frame["events"]: previous=frame["events"]
        else: frame["events"]=[dict(e,t=frame["t"]) for e in previous]
    payload["frames"]=sorted(existing.values(),key=lambda f:f["t"])
    payload["time_range"].update(min_s=tmin,max_s=tmax,dt_s=dt)
    for tid,rows in groups.items():
        rows.sort(key=lambda m:m["enter_hrs"])
        for m in rows:
            r=resources[m["resource_id"]]
            path=r.path if m["direction"]>=0 else list(reversed(r.path))
            if len(path)<2: continue
            ts=np.linspace(m["enter_hrs"]*3600,m["exit_hrs"]*3600,len(path)).tolist()
            payload["trips"].append({"train_id":tid,"segment_id":r.id,"service_type":"passenger","state":"running",
                                    "violation":False,"violation_kind":None,"path":path,"timestamps":ts})
            for frame in payload["frames"]:
                if not ts[0]<=frame["t"]<ts[-1]: continue
                u=(frame["t"]-ts[0])/(ts[-1]-ts[0])*(len(path)-1)
                i=min(int(u),len(path)-2);fraction=u-i
                lon,lat=np.array(path[i])*(1-fraction)+np.array(path[i+1])*fraction
                violation=next((c for c in report["conflicts"] if tid in c["trains"] and abs(c["time_hrs"]*3600-frame["t"])<dt),None)
                frame["events"].append({"t":frame["t"],"train_id":tid,"service_type":"passenger","segment_id":r.id,
                    "lat":float(lat),"lon":float(lon),"state":"running","speed":r.length_km/(m["exit_hrs"]-m["enter_hrs"]),
                    "position_km":r.length_km*u/(len(path)-1),"load_tons":0,"utilization":0,"siding_id":None,
                    "violation":violation is not None,"violation_kind":violation["kind"] if violation else None})
    report["displayed_passenger_services"]=len(groups)
