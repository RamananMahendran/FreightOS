"""Exogenous passenger dispatch and histories, independent of model and GA.

The conservative resource map merges unknown parallel lines. Published timings
can conflict under that abstraction. Reconciliation delays whole passenger
itineraries at their origin and records the shift; it never calls them published.
"""
from collections import defaultdict
import numpy as np
from .contracts import Movement


def dispatch_passengers(planned, resources, seed=0, disrupted=False):
    rng=np.random.default_rng(seed)
    lookup={r.id:r for r in resources}
    grouped=defaultdict(list)
    for m in planned: grouped[m.train_id].append(m)
    occupied=defaultdict(list)
    result,shifts=[],{}
    ordered=sorted(grouped,key=lambda tid:min(m.enter_hrs for m in grouped[tid]))
    # A shared disruption has correlated effects without consulting predictions.
    incident_start=float(rng.uniform(6,14))
    incident_end=incident_start+(3 if disrupted else 1.5)
    for tid in ordered:
        route=sorted(grouped[tid],key=lambda m:m.enter_hrs)
        origin=route[0].enter_hrs
        jitter=float(rng.gamma(1.4,0.035)) if seed else 0.0
        if seed and incident_start<=origin<=incident_end:
            jitter+=float(rng.uniform(0.15,0.8 if disrupted else 0.4))
        shift=jitter
        for _ in range(20000):
            extra=0.0
            for m in route:
                r=lookup[m.resource_id]
                a,b=m.enter_hrs+shift,m.exit_hrs+shift+r.clearance_hrs
                for key in [r.id,*r.conflict_groups]:
                    for x,y in occupied[key]:
                        if a<y-1e-9 and b>x+1e-9:
                            extra=max(extra,y-a)
            if extra<=1e-9: break
            shift+=extra
        else: raise ValueError("Passenger scenario could not be reconciled")
        shifts[tid]=shift
        for m in route:
            actual=m.model_copy(update={"enter_hrs":m.enter_hrs+shift,"exit_hrs":m.exit_hrs+shift})
            result.append(actual)
            r=lookup[m.resource_id]
            for key in [r.id,*r.conflict_groups]:
                occupied[key].append((actual.enter_hrs,actual.exit_hrs+r.clearance_hrs))
    return result,shifts


def history(planned,actual,resource_ids,horizon=24,step=0.25):
    """Observation at t contains only passages whose actual exit is <=t."""
    count=int(horizon/step)+1
    x=np.zeros((count,len(resource_ids),4),dtype=np.float32)
    index={rid:i for i,rid in enumerate(resource_ids)}
    expected=defaultdict(list)
    for m in planned: expected[(m.train_id,m.resource_id)].append(m)
    occurrence=defaultdict(int)
    observations=defaultdict(list)
    for m in sorted(actual,key=lambda m:(m.train_id,m.enter_hrs)):
        key=(m.train_id,m.resource_id)
        k=occurrence[key]; occurrence[key]+=1
        if k>=len(expected[key]): raise ValueError("Actual passage lacks planned identity")
        baseline=expected[key][k]
        delay=max(0,m.exit_hrs-baseline.exit_hrs)
        bin_index=max(0,int(np.ceil(m.exit_hrs/step)))
        if bin_index<count:
            observations[(bin_index,index[m.resource_id])].append(delay)
    for t in range(count):
        if t: x[t,:,0]=x[t-1,:,0]
        for n in range(len(resource_ids)):
            if (t,n) in observations: x[t,n,0]=np.mean(observations[(t,n)])*60
        x[t,:,2]=np.sin(2*np.pi*t*step/24)
        x[t,:,3]=np.cos(2*np.pi*t*step/24)
    for m in planned:
        k=int(m.enter_hrs/step)
        if 0<=k<count: x[k,index[m.resource_id],1]+=1
    return x
