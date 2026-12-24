"""Independent interval verifier. Does not import the GA or reservation decoder."""
from collections import defaultdict
from Module3.passenger.contracts import Movement


def conflicts(movements,resources):
    lookup={r.id:r for r in resources}
    groups=defaultdict(list)
    for m in movements:
        if m.resource_id not in lookup: raise ValueError(f"Unknown resource {m.resource_id}")
        r=lookup[m.resource_id]
        for key in [r.id,*r.conflict_groups]:
            groups[key].append((m.enter_hrs,m.exit_hrs+r.clearance_hrs,m.train_id,m.service_type))
    found=[]
    for key,rows in groups.items():
        capacity=lookup[key].capacity if key in lookup else 1
        events=[]
        # Round only for boundary comparison (36 microseconds), so accumulated
        # floating point sums do not turn touching half-open intervals into hits.
        for i,(a,b,_,_) in enumerate(rows): events.extend([(round(a,8),1,i),(round(b,8),0,i)])
        active=set()
        seen=set()
        for timestamp,start,i in sorted(events):
            if not start:
                active.discard(i);continue
            active.add(i)
            trains={rows[j][2]:rows[j][3] for j in active}
            if len(trains)<=capacity: continue
            ids=tuple(sorted(trains))
            if ids in seen: continue
            seen.add(ids)
            kinds=set(trains.values())
            kind=("PASSENGER_INPUT_CONFLICT" if kinds=={"passenger"} else
                  "FREIGHT_PASSENGER_CONFLICT" if "passenger" in kinds else "FREIGHT_RESOURCE_CONFLICT")
            found.append({"kind":kind,"resource_id":key,"trains":list(ids),"time_hrs":timestamp})
    return sorted(found,key=lambda x:x["time_hrs"])


def check_submitted(plan):
    ctx=plan.passenger_context
    if ctx is None: return []
    errors=[]; resources={r.id:r for r in ctx.resources}
    trains={t.id:t for t in plan.trains}
    for tid in plan.unscheduled_trains:
        if tid not in trains: errors.append(f"Unknown unscheduled train {tid}")
        if plan.resource_schedule.get(tid): errors.append(f"Unscheduled train {tid} emits movements")
        if tid in plan.allocation.values(): errors.append(f"Unscheduled train {tid} has shipped cargo")
    if set(plan.resource_schedule)-set(trains): errors.append("Schedule contains unknown train")
    for tid,t in trains.items():
        if tid in plan.unscheduled_trains: continue
        rows=plan.resource_schedule.get(tid,[])
        route=ctx.routes.get(tid,[])
        if not rows or not route:
            errors.append(f"Missing submitted route/schedule for {tid}");continue
        if any(m.resource_id not in resources for m in rows):
            errors.append(f"Unmapped schedule for {tid}");continue
        running=[m for m in rows if resources[m.resource_id].kind=="section"]
        if [(m.resource_id,m.direction) for m in running]!=[(r.resource_id,r.direction) for r in route]:
            errors.append(f"Route order/direction mismatch for {tid}");continue
        if rows[0].enter_hrs<max(t.ready_time_hrs,ctx.cutoff_hrs)-1e-8:
            errors.append(f"{tid} departs before ready/observation cutoff")
        if rows[-1].exit_hrs>ctx.horizon_hrs+1e-8: errors.append(f"{tid} exceeds horizon")
        for row in rows:
            if row.train_id!=tid or row.service_type!="freight": errors.append(f"Movement identity mismatch for {tid}")
        for m,r in zip(running,route):
            if m.exit_hrs-m.enter_hrs<r.duration_hrs-1e-8: errors.append(f"{tid} traversal shorter than declared duration")
        for a,b in zip(rows,rows[1:]):
            if abs(a.exit_hrs-b.enter_hrs)>1e-8: errors.append(f"{tid} has an unreserved gap/overlap")
        for i,m in enumerate(rows):
            if resources[m.resource_id].kind=="holding":
                previous=next((r for r in route if i and r.resource_id==rows[i-1].resource_id),None)
                if not previous or previous.holding_after!=m.resource_id or resources[m.resource_id].length_km<0.7:
                    errors.append(f"{tid} uses an unpermitted/short holding location")
        if plan.claimed_arrivals and abs(plan.claimed_arrivals.get(tid,-1)-rows[-1].exit_hrs)>1e-6:
            errors.append(f"{tid} claimed arrival differs from submitted schedule")
    if not errors:
        for c in conflicts([*ctx.reservations,*[m for rows in plan.resource_schedule.values() for m in rows]],ctx.resources):
            errors.append(f"{c['kind']} {c['resource_id']} {','.join(c['trains'])}")
    return errors


def verify_run(plan,run):
    ctx=plan.passenger_context
    if ctx is None: return None
    resources={r.id:r for r in ctx.resources}
    actual=[]; deviations=[]
    for tid,tr in run.trains.items():
        route=ctx.routes.get(tid,[])
        total=sum(resources[r.resource_id].length_km for r in route)
        position=0.0
        planned=plan.resource_schedule.get(tid,[])
        if planned and abs(planned[0].enter_hrs-tr.depart_hrs)>1e-6:
            deviations.append({"train_id":tid,"kind":"departure","planned_hrs":planned[0].enter_hrs,"actual_hrs":tr.depart_hrs})
        explicit=getattr(tr.profile,"resource_movements",None)
        if explicit is not None:
            actual.extend(m.model_copy(update={"enter_hrs":tr.depart_hrs+a/3600,"exit_hrs":tr.depart_hrs+b/3600}) for m,a,b in explicit)
        for leg in route:
            start_m=position/total*tr.profile.length_m
            position+=resources[leg.resource_id].length_km
            end_m=position/total*tr.profile.length_m
            enter=tr.depart_hrs+tr.profile.time_at_position(start_m)/3600
            exit=tr.depart_hrs+tr.profile.time_at_position(end_m)/3600
            if explicit is None:
                stalls=[ph for ph in tr.profile.phases if ph.kind=='stall' and abs(ph.s0-start_m)<1e-5]
                if stalls: enter=tr.depart_hrs+max(ph.t1 for ph in stalls)/3600
                actual.append(Movement(train_id=tid,resource_id=leg.resource_id,enter_hrs=enter,
                                       exit_hrs=max(exit,enter+1e-9),direction=leg.direction))
                if leg.holding_after:
                    for ph in tr.profile.phases:
                        if ph.kind=='stall' and abs(ph.s0-end_m)<1e-5:
                            actual.append(Movement(train_id=tid,resource_id=leg.holding_after,
                                                   enter_hrs=tr.depart_hrs+ph.t0/3600,exit_hrs=tr.depart_hrs+ph.t1/3600))
        if planned and abs(planned[-1].exit_hrs-tr.arrive_hrs)>1e-3:
            deviations.append({"train_id":tid,"kind":"arrival","planned_hrs":planned[-1].exit_hrs,"actual_hrs":tr.arrive_hrs})
    passenger=plan.passenger_actual or ctx.reservations
    found=conflicts([*actual,*passenger],ctx.resources)
    submitted_errors=check_submitted(plan)
    return {"coverage_status":ctx.coverage,"simulation_only":True,"gaps":ctx.gaps,
            "included_movements_passed":not found and not submitted_errors and not deviations,"conflicts":found,"schedule_deviations":deviations,
            "submitted_errors":submitted_errors,"freight_actual":[m.model_dump() for m in actual],
            "passenger_movements":[m.model_dump() for m in passenger],
            "unscheduled_trains":plan.unscheduled_trains,"forecast_status":ctx.forecast_status,
            "model_version":ctx.model_version,"forecast_count":len(ctx.forecasts),
            "forecasts":[f.model_dump() for f in ctx.forecasts],"provenance":ctx.provenance,
            "epoch":ctx.epoch,"snapshot":plan.schedule_snapshot}
