"""All times are hours, loads are metric tonnes. A route is an ordered tuple of (resource, duration)."""
from typing import NamedTuple
from collections import defaultdict
from math import isfinite

EPS = 1e-6

class Cargo(NamedTuple):
    od: str
    weight: float
    priority: float
    release: float
    due: float

class Train(NamedTuple):
    od: str
    cap: float
    ready: float
    route: tuple

class Problem(NamedTuple):
    cargos: tuple
    trains: tuple
    policy: str = 'hard'
    horizon: float = 48.
    gap: float = .25

class Plan(NamedTuple):
    allocation: tuple  # -1 means unassigned
    entries: tuple     # empty for inactive trains
    objective: float

def compatible(p):
    by_od = defaultdict(list)
    for i,t in enumerate(p.trains):
        by_od[t.od].append((i,t,sum(d for _,d in t.route)))
    return [tuple(i for i,t,d in by_od[c.od] if c.weight<=t.cap and
                  max(c.release,t.ready)+d<=p.horizon) for c in p.cargos]

def validate(p,plan):
    """Rebuild every KPI directly from assignments and entry times."""
    a,e,j = plan
    def check(ok, reason):
        if not ok:
            raise ValueError(reason)
    check(p.policy in ('hard','soft') and len(a)==len(p.cargos) and len(e)==len(p.trains),'shape/policy')
    loads = [0.]*len(e)
    events = defaultdict(list)
    total = assigned = late = penalty = 0.
    for c,i in zip(p.cargos,a):
        check(type(i) is int and -1<=i<len(e),'assignment')
        total += c.priority
        if i==-1:
            continue
        t = p.trains[i]
        check(c.od==t.od and len(e[i])==len(t.route) and e[i][0]+EPS>=c.release,'route/release')
        loads[i] += c.weight
        assigned += c.priority
        late += c.priority*max(0,e[i][-1]+t.route[-1][1]-c.due)
    util = []
    for t,load,times in zip(p.trains,loads,e):
        check(bool(load)==bool(times) and load<=t.cap+EPS,'activation/capacity')
        if not load:
            continue
        if p.policy=='hard':
            check(load+EPS>=.6*t.cap,'underload')
        else:
            penalty += .5*max(0,.6-load/t.cap)
        util.append(100*load/t.cap)
        ready = t.ready
        for x,(s,d) in zip(times,t.route):
            check(isfinite(x) and x+EPS>=ready,'precedence')
            events[s].append(x)
            ready = x+d
        check(ready<=p.horizon+EPS,'horizon')
    for times in events.values():
        times.sort()
        check(all(y-x+EPS>=p.gap for x,y in zip(times,times[1:])),'headway')
    score = .5*(total-assigned+late/48)/(total or 1)+penalty
    check(abs(score-j)<=EPS,'objective')
    return dict(objective=score,service=100*(1-score),assigned=len(a)-a.count(-1),
                allocation_pct=100*(len(a)-a.count(-1))/(len(a) or 1),
                priority=assigned,weighted_tardiness=late,tonnes=sum(loads),
                active=len(util),utilization=util,remaining=[t.cap-l for t,l in zip(p.trains,loads)])
