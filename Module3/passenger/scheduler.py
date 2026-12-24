"""Deterministic reservation decoder used by every GA evaluation path.

Passenger movements cannot be changed. Unknown future scenario outcomes are not
part of this API. Reservation intervals include clearance and are half-open.
"""
from __future__ import annotations
from collections import defaultdict
from hashlib import sha256
import json
from .contracts import Movement, PassengerContext


class ReservationScheduler:
    def __init__(self, context: PassengerContext):
        self.context=PassengerContext.model_validate(context.model_dump())
        self.resources={r.id:r for r in self.context.resources}
        self.signature=sha256(self.context.model_dump_json().encode()).hexdigest()[:16]
        self.cache={}
        self.forecasts=defaultdict(list)
        for f in self.context.forecasts: self.forecasts[f.resource_id].append(f)
        self.base=defaultdict(list)
        for m in self.context.reservations:
            candidates=sorted(self.forecasts[m.resource_id],key=lambda f:f.horizon_hrs)
            f=next((f for f in candidates if f.origin_hrs+f.horizon_hrs>=m.enter_hrs),None)
            buffer=f.upper_delay_hrs if f else 0.0
            self._reserve(self.base,m,buffer)

    def keys(self,rid):
        return [rid,*self.resources[rid].conflict_groups]

    def _reserve(self,index,m,buffer=0.0):
        end=m.exit_hrs+self.resources[m.resource_id].clearance_hrs+buffer
        for key in self.keys(m.resource_id):
            index[key].append((m.enter_hrs,end,m.train_id))

    def _available(self,index,rid,start,duration,tid):
        # Reserving holding resources exclusively is conservative when capacity>1.
        for _ in range(10000):
            end=start+duration+self.resources[rid].clearance_hrs
            conflicts=[b for key in self.keys(rid) for a,b,t in index.get(key,[])
                       if t!=tid and start<b-1e-9 and end>a+1e-9]
            if not conflicts: return start
            start=max(conflicts)
            if start>self.context.horizon_hrs: return start
        raise ValueError("Reservation search exceeded interval limit")

    def decode(self,sequence,trains):
        key=tuple((tid,float(trains[tid]["ready_time_hrs"])) for tid in sequence)
        if key in self.cache: return self.cache[key]
        occupied=defaultdict(list,{k:list(v) for k,v in self.base.items()})
        movements,arrivals,unscheduled={}, {}, {}
        for tid in sequence:
            route=self.context.routes.get(tid)
            if not route:
                unscheduled[tid]="No mapped resource route"
                continue
            departure=max(float(trains[tid]["ready_time_hrs"]),self.context.cutoff_hrs)
            accepted=None
            for _ in range(10000):
                cursor=departure
                trial=[]
                restart=None
                for i,leg in enumerate(route):
                    available=self._available(occupied,leg.resource_id,cursor,leg.duration_hrs,tid)
                    if available>cursor+1e-9:
                        hold=route[i-1].holding_after if i else None
                        if hold and self.resources[hold].length_km>=0.7 and self._available(occupied,hold,cursor,available-cursor,tid)<=cursor+1e-9:
                            trial.append(Movement(train_id=tid,resource_id=hold,enter_hrs=cursor,exit_hrs=available))
                        else:
                            restart=departure+(available-cursor)
                            break
                    trial.append(Movement(train_id=tid,resource_id=leg.resource_id,enter_hrs=available,
                                          exit_hrs=available+leg.duration_hrs,direction=leg.direction))
                    cursor=available+leg.duration_hrs
                if restart is not None:
                    departure=restart
                elif cursor<=self.context.horizon_hrs+1e-9:
                    accepted=trial
                    break
                else: break
                if departure>=self.context.horizon_hrs: break
            if accepted is None:
                unscheduled[tid]="No feasible slot found within horizon/search budget"
                continue
            movements[tid]=accepted
            arrivals[tid]=accepted[-1].exit_hrs
            for m in accepted: self._reserve(occupied,m)
        result=(arrivals,movements,unscheduled)
        if len(self.cache)>=4096: self.cache.clear()
        self.cache[key]=result
        return result
