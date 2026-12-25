"""Simulation telemetry emitter & spatial replay builder for Module 4."""
from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

from .cosim import SimRun, TrainRun
from .geo import FreightNetworkGeo, TrackGeometry, get_network_geo
from .kpi import SafetyEvent
from .schemas import Plan

HRS = 3600.0


def _active_violation(
    train_id: str,
    t_s: float,
    safety_events: List[SafetyEvent],
    window_before_s: float = 15.0,
    window_after_s: float = 180.0,
) -> Optional[SafetyEvent]:
    """Returns the highest-severity SafetyEvent involving `train_id` near `t_s`, if any."""
    best: Optional[SafetyEvent] = None
    for ev in safety_events:
        if train_id not in ev.trains:
            continue
        ev_t_s = ev.t_hrs * HRS
        if ev_t_s - window_before_s <= t_s <= ev_t_s + window_after_s:
            if best is None or "COLLISION" in ev.kind:
                best = ev
    return best


def _train_state_at(
    tr: TrainRun,
    t_s: float,
    geom: TrackGeometry,
) -> Tuple[str, float, float, float, float]:
    """Evaluates (state, position_m, speed_kmh, lon, lat) for `tr` at sim time `t_s` (seconds)."""
    start_hrs = tr.yard_arrival_hrs if tr.yard_arrival_hrs is not None else tr.ready_hrs
    start_s = start_hrs * HRS
    ready_s = tr.ready_hrs * HRS
    depart_s = tr.depart_hrs * HRS
    arrive_s = tr.arrive_hrs * HRS

    if t_s < start_s - 1e-6:
        lon, lat = geom.origin_coord
        return "scheduled", 0.0, 0.0, lon, lat
    if t_s < ready_s - 1e-6:
        lon, lat = geom.origin_coord
        return "dwelling", 0.0, 0.0, lon, lat
    if t_s < depart_s - 1e-6:
        lon, lat = geom.siding_coord
        return "waiting_siding" if geom.siding_id else "waiting_origin", 0.0, 0.0, lon, lat
    if t_s < arrive_s - 1e-6:
        t_rel = t_s - depart_s
        stalled = any(ph.kind == "stall" and ph.t0 <= t_rel <= ph.t1 for ph in tr.profile.phases)
        pos_m = float(tr.profile.position_at(t_rel))
        speed_kmh = 0.0 if stalled else round(float(tr.profile.speed_at(t_rel)) * 3.6, 2)
        state = "dwelling" if stalled else "running"
        frac = pos_m / max(tr.profile.length_m, 1.0)
        lon, lat = geom.interpolate(frac)
        return state, pos_m, speed_kmh, lon, lat

    lon, lat = geom.dest_coord
    return "arrived", tr.profile.length_m, 0.0, lon, lat


def _build_train_trips(
    tr: TrainRun,
    geom: TrackGeometry,
    safety_events: List[SafetyEvent],
    dt_s: float,
) -> List[dict]:
    """Builds contiguous (state, violation)-segmented trip paths for Deck.gl TripsLayer."""
    depart_s = tr.depart_hrs * HRS
    arrive_s = tr.arrive_hrs * HRS
    if arrive_s <= depart_s + 1e-6:
        return []

    sample_ts: List[float] = []
    t = depart_s
    while t < arrive_s:
        sample_ts.append(round(t, 2))
        t += dt_s
    # Inject exact safety-event timestamps on this train so TripsLayer catches brief violations
    for ev in safety_events:
        if tr.train_id in ev.trains:
            ev_s = ev.t_hrs * HRS
            if depart_s <= ev_s <= arrive_s:
                sample_ts.append(round(ev_s, 2))
    sample_ts.append(round(arrive_s, 2))
    # Preserve rail vertices in the animated path rather than drawing chords
    # across curves between widely spaced temporal samples.
    for chainage in geom.cum_dist_m:
        pos=chainage/max(geom.total_geo_m,1)*tr.profile.length_m
        sample_ts.append(round(depart_s+tr.profile.time_at_position(pos),2))
    sample_ts = sorted(set(sample_ts))

    segments: List[dict] = []
    curr: Optional[dict] = None

    for ts in sample_ts:
        state, pos_m, speed_kmh, lon, lat = _train_state_at(tr, ts, geom)
        if state == "arrived" and ts >= arrive_s - 1e-6:
            # Keep final point under the preceding active state
            state = curr["state"] if curr else "running"
        ev = _active_violation(tr.train_id, ts, safety_events)
        viol = ev is not None
        viol_kind = ev.kind if ev else None

        if curr is None or curr["state"] != state or curr["violation"] != viol:
            if curr is not None:
                # Duplicate boundary vertex so adjacent colored segments join seamlessly
                curr["path"].append([lon, lat])
                curr["timestamps"].append(ts)
                if len(curr["path"]) >= 2:
                    segments.append(curr)
            curr = {
                "train_id": tr.train_id,
                "segment_id": tr.segment_id,
                "state": state,
                "violation": viol,
                "violation_kind": viol_kind,
                "path": [[lon, lat]],
                "timestamps": [ts],
            }
        else:
            curr["path"].append([lon, lat])
            curr["timestamps"].append(ts)

    if curr is not None and len(curr["path"]) >= 2:
        segments.append(curr)
    return segments


def build_simulation_payload(
    sim_run: SimRun,
    plan: Plan,
    safety_events: List[SafetyEvent],
    verdict: str,
    mitigated: bool,
    intervention_delay_s: Optional[Dict[str, float]] = None,
    dt_sample_s: float = 30.0,
    geo: Optional[FreightNetworkGeo] = None,
    metadata: Optional[dict] = None,
) -> dict:
    """Produces a complete geospatial replay + frame-stream dictionary for FastAPI & Deck.gl."""
    if geo is None and plan.passenger_context is not None and all(
            len(r.path)>=2 for r in plan.passenger_context.resources if r.kind=='section'):
        from .resource_geo import from_resource_plan
        geo=from_resource_plan(plan)
    net = geo or get_network_geo()
    train_plan_map = {t.id: t for t in plan.trains}
    segment_map = {s.id: s for s in plan.segments}

    # Resolve 2D track geometry per train corridor
    train_geoms: Dict[str, TrackGeometry] = {}
    corridors_out: Dict[str, dict] = {}
    active_stations: Dict[str, dict] = {}
    active_sidings: Dict[str, dict] = {}

    for tid, tr in sim_run.trains.items():
        tp = train_plan_map[tid]
        geom = net.resolve_corridor(tp.origin, tp.destination, tr.segment_id)
        train_geoms[tid] = geom

        corridor_key = (tr.segment_id, tp.origin, tp.destination)
        if corridor_key not in corridors_out:
            corridors_out[corridor_key] = {
                "segment_id": tr.segment_id,
                "origin": tp.origin,
                "destination": tp.destination,
                "route_source": segment_map[tr.segment_id].route_source if tr.segment_id in segment_map else None,
                "speed_limit_kmh": round(tr.v_limit_mps * 3.6, 2),
                "length_km": round(tr.profile.length_m / 1000.0, 2),
                "geo_length_km": round(geom.total_geo_m / 1000.0, 2),
                "path": [[lon, lat] for lon, lat in geom.path],
            }

        for st_id, coord, role in (
            (tp.origin, geom.origin_coord, "origin"),
            (tp.destination, geom.dest_coord, "destination"),
        ):
            st_meta = net.station_by_id.get(st_id, {})
            active_stations[st_id] = {
                "id": st_id,
                "name": st_meta.get("name", st_id),
                "lon": coord[0],
                "lat": coord[1],
                "kind": st_meta.get("kind", "yard" if role == "origin" else "station"),
                "active": True,
            }

        if geom.siding_id:
            active_sidings[geom.siding_id] = {
                "id": geom.siding_id,
                "name": geom.siding_name,
                "lon": geom.siding_coord[0],
                "lat": geom.siding_coord[1],
                "segment_id": tr.segment_id,
                "active": True,
            }

    # Determine overall simulation time window (seconds)
    starts = [
        (tr.yard_arrival_hrs if tr.yard_arrival_hrs is not None else tr.ready_hrs) * HRS
        for tr in sim_run.trains.values()
    ]
    ends = [tr.arrive_hrs * HRS for tr in sim_run.trains.values()]
    t_min_s = round(min(starts, default=0.0), 2)
    t_max_s = round(max(ends, default=3600.0), 2)
    span_s = max(t_max_s - t_min_s, 60.0)
    effective_dt = max(float(dt_sample_s), span_s / 600.0)

    # Build sample grid + exact safety event timestamps
    sample_times: List[float] = []
    t = t_min_s
    while t < t_max_s:
        sample_times.append(round(t, 2))
        t += effective_dt
    for ev in safety_events:
        ev_s = round(ev.t_hrs * HRS, 2)
        if t_min_s <= ev_s <= t_max_s:
            sample_times.append(ev_s)
    sample_times.append(t_max_s)
    sample_times = sorted(set(sample_times))

    # Build frame-by-frame event stream
    frames: List[dict] = []
    for ts in sample_times:
        events_at_t: List[dict] = []
        for tid, tr in sim_run.trains.items():
            geom = train_geoms[tid]
            state, pos_m, speed_kmh, lon, lat = _train_state_at(tr, ts, geom)
            ev = _active_violation(tid, ts, safety_events)
            events_at_t.append({
                "t": ts,
                "train_id": tid,
                "lat": lat,
                "lon": lon,
                "segment_id": tr.segment_id,
                "state": state,
                "speed": speed_kmh,
                "position_km": round(pos_m / 1000.0, 2),
                "load_tons": round(tr.load_tons, 1),
                "utilization": round(tr.utilization, 3),
                "siding_id": geom.siding_id,
                "violation": ev is not None,
                "violation_kind": ev.kind if ev else None,
            })
        frames.append({"t": ts, "events": events_at_t})

    # Build TripsLayer segments
    trips: List[dict] = []
    for tid, tr in sim_run.trains.items():
        trips.extend(_build_train_trips(tr, train_geoms[tid], safety_events, effective_dt))

    # Map safety events onto coordinates
    mapped_safety: List[dict] = []
    for idx, ev in enumerate(safety_events):
        ref_tid = next((tid for tid in ev.trains if tid in train_geoms), None)
        if ref_tid is None:
            ref_tid = next((tid for tid, tr in sim_run.trains.items() if tr.segment_id == ev.segment_id), None)
        lon, lat = (80.275, 13.0827)
        if ref_tid is not None:
            tr = sim_run.trains[ref_tid]
            frac = (ev.chainage_km * 1000.0) / max(tr.profile.length_m, 1.0)
            lon, lat = train_geoms[ref_tid].interpolate(frac)
            if plan.passenger_context is not None:
                _,_,_,lon,lat=_train_state_at(tr,ev.t_hrs*HRS,train_geoms[ref_tid])
        elif plan.passenger_context is not None:
            resource=next((r for r in plan.passenger_context.resources if r.id==ev.segment_id or ev.segment_id in r.conflict_groups),None)
            if resource is not None and resource.path:
                lon,lat=resource.path[len(resource.path)//2]
        mapped_safety.append({
            "id": f"HAZARD_{idx + 1}",
            "kind": ev.kind,
            "segment_id": ev.segment_id,
            "trains": list(ev.trains),
            "t": round(ev.t_hrs * HRS, 2),
            "t_hrs": round(ev.t_hrs, 4),
            "chainage_km": round(ev.chainage_km, 2),
            "gap_m": round(ev.gap_m, 1),
            "required_m": round(ev.required_m, 1),
            "convoy": ev.convoy,
            "location": ev.location,
            "lon": lon,
            "lat": lat,
        })

    # Background stations & sidings (merge active flags with full Chennai network context)
    bg_stations = []
    for st in net.stations:
        if st["id"] in active_stations:
            bg_stations.append(active_stations[st["id"]])
        else:
            bg_stations.append({**st, "active": False})
    for st_id, st in active_stations.items():
        if not any(x["id"] == st_id for x in bg_stations):
            bg_stations.append(st)

    bg_sidings = []
    for sd in net.sidings:
        if sd["id"] in active_sidings:
            bg_sidings.append(active_sidings[sd["id"]])
        else:
            bg_sidings.append({**sd, "segment_id": None, "active": False})
    for sd_id, sd in active_sidings.items():
        if not any(x["id"] == sd_id for x in bg_sidings):
            bg_sidings.append(sd)

    train_summaries = [
        {
            "train_id": tid,
            "segment_id": tr.segment_id,
            "origin": train_plan_map[tid].origin,
            "destination": train_plan_map[tid].destination,
            "origin_name": active_stations[train_plan_map[tid].origin]["name"],
            "destination_name": active_stations[train_plan_map[tid].destination]["name"],
            "loco": sim_run.locos[tid].name if tid in sim_run.locos else "WAG_9",
            "wagon_type": tr.wagon_type,
            "wagon_count": tr.wagon_count,
            "gross_tons": round(tr.mass_t, 2),
            "resistance_model": (
                None if tid not in sim_run.locos else
                "constant override" if sim_run.locos[tid].rolling_resistance is not None else
                f"{sim_run.locos[tid].davis.source} proxy"
            ),
            "ready_hrs": round(tr.ready_hrs, 3),
            "depart_hrs": round(tr.depart_hrs, 3),
            "arrive_hrs": round(tr.arrive_hrs, 3),
            "dwell_hrs": round(tr.dwell_hrs, 3) if tr.dwell_hrs is not None else 0.0,
            "yard_wait_hrs": round(tr.yard_wait_hrs, 3) if tr.yard_wait_hrs is not None else 0.0,
            "peak_speed_kmh": round(tr.peak_speed_kmh, 1),
            "load_tons": round(tr.load_tons, 1),
            "utilization": round(tr.utilization, 3),
            "intervention_delay_s": round((intervention_delay_s or {}).get(tid, 0.0), 2),
        }
        for tid, tr in sim_run.trains.items()
    ]

    return {
        "network_source": net.source,
        "verdict": verdict,
        "mitigated": mitigated,
        "time_range": {"min_s": t_min_s, "max_s": t_max_s, "dt_s": round(effective_dt, 2)},
        "summary": {
            "trains_count": len(sim_run.trains),
            "corridors_count": len(corridors_out),
            "safety_violations": len(mapped_safety),
            "max_intervention_delay_s": round(max((intervention_delay_s or {}).values(), default=0.0), 2),
            **(metadata or {}),
        },
        "corridors": list(corridors_out.values()),
        "track_lines": net.track_lines,
        "stations": bg_stations,
        "sidings": bg_sidings,
        "trains": train_summaries,
        "trips": trips,
        "frames": frames,
        "safety_events": mapped_safety,
    }
