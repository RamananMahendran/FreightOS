"""FastAPI + WebSocket Digital Twin Service for FreightOS Module 4.

Exposes:
  - GET  /health                   Service & freight_network status
  - GET  /api/v1/sim/network       Active track geometry, stations, and sidings
  - POST /api/v1/sim/run           Runs Module 2->3->4 pipeline and returns full replay payload
  - POST /api/v1/sim/plan          Simulates an arbitrary Module 3 Plan JSON and returns replay payload
  - GET  /api/v1/sim/runs/{run_id} Fetches a previously executed simulation payload
  - POST /execute-co-sim           Gatekeeper verification contract (Spec Section 6.7 / yet_to_do #1)
  - WS   /ws/sim                   Live paced WebSocket telemetry stream + playback control
  - WS   /ws/sim/{run_id}          Stream an existing run_id over WebSocket
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
import contextlib
from dataclasses import dataclass, replace
from threading import Lock
from pathlib import Path
import sys
import time
from typing import Dict, List, Literal, Optional, Tuple
import uuid

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field, ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
MODULE4_DIR = ROOT_DIR / "Module4"
MODULE3_DIR = ROOT_DIR / "Module3"
MODULE2_DIR = ROOT_DIR / "Module2"

for _p in (str(ROOT_DIR), str(MODULE4_DIR), str(MODULE3_DIR), str(MODULE2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Module3.optimizer import FreightHeuristicSolverImproved
from Module3.run_module3 import (
    build_track_infrastructure,
    fetch_actual_cargos_from_module2,
    provision_fleet_for_corridors,
)
from Module3.virtual_coupling import VirtualCouplingPlanner

from .adapters import plan_from_solver_result
from .cosim import SimRun, simulate_plan
from .geo import get_network_geo
from .kpi import SafetyConfig, SafetyEvent, delay_reduction_pct, evaluate_safety
from .moving_block import assess
from .params import YardParams
from .scenarios import Breakdown, Delay, LineClosure, Scenario
from .schemas import Cargo, Plan, Segment, SimRequest, RunValidationResult
from .telemetry import build_simulation_payload
from .tier1_checker import Tier1Config, check_plan

HRS = 3600.0
MAX_CACHED_RUNS = 16


class SimulationSettings(BaseModel):
    loco_type: Literal["WAG_9", "WAG_12B", "WDG_4D"] = "WAG_9"
    simulate_yard: bool = True
    mitigated: bool = True
    v2v_headway_s: float = Field(default=180.0, ge=10.0, le=1800.0)
    force_headway_s: Optional[float] = Field(default=None, ge=10.0, le=1800.0)
    dt_sample_s: float = Field(default=30.0, ge=5.0, le=300.0)


class SimControlRequest(SimulationSettings):
    benchmark_corridor: Optional[str] = None
    benchmark_scenario: int = Field(default=48,ge=0,le=100000)
    passenger_aware: bool = False
    passenger_seed: int = Field(default=7, ge=0, le=100000)
    use_stgnn: bool = True
    observation_cutoff_hrs: float = Field(default=0.0, ge=0, lt=24)
    n_cargos: int = Field(default=30, ge=5, le=200)
    inject_breakdown: bool = False
    breakdown_train_id: Optional[str] = None
    breakdown_at_km: float = Field(default=30.0, ge=1.0, le=300.0)
    breakdown_duration_hrs: float = Field(default=1.25, ge=0.05, le=4.0)
    inject_delay_train_id: Optional[str] = None
    delay_hrs: float = Field(default=0.0, ge=0.0, le=6.0)
    reroute_train_id: Optional[str] = None
    reroute_segment_id: Optional[str] = None


class CustomPlanRequest(SimulationSettings):
    plan: Plan


@dataclass(frozen=True)
class StoredRun:
    plan: Plan
    settings: SimulationSettings
    scenario: Scenario
    metadata: dict
    result: SimRun
    payload: dict


_PLAN_CACHE: Dict[int, Tuple[Plan, float, int]] = {}
_RUN_STORE: OrderedDict[str, StoredRun] = OrderedDict()
_store_lock = Lock()


def _lookup_run(run_id: str) -> StoredRun:
    with _store_lock:
        run = _RUN_STORE.get(run_id)
    if run is None:
        raise HTTPException(404, "Simulation run expired or unavailable. Run the dashboard simulation again.")
    return run


def _get_or_build_plan(n_cargos: int) -> Tuple[Plan, float, int]:
    """Builds and caches Module 2 -> Module 3 GA+OPT Plan for `n_cargos`."""
    raw_cargos = fetch_actual_cargos_from_module2()
    active_cargos = raw_cargos[:n_cargos]
    trains = provision_fleet_for_corridors(active_cargos)
    segments = build_track_infrastructure(trains)
    cached = _PLAN_CACHE.get(n_cargos)
    if cached:
        previous = cached[0]
        if (previous.segments == [Segment.model_validate(s) for s in segments]
                and previous.cargos == [Cargo.model_validate(c) for c in active_cargos]):
            return cached

    t0 = time.perf_counter()
    solver = FreightHeuristicSolverImproved(
        trains=trains,
        cargos=active_cargos,
        segments=segments,
        max_iterations=200,
        convergence_patience=20,
    )
    solver_res = solver.solve()
    opt_s = round(time.perf_counter() - t0, 3)

    vc_planner = VirtualCouplingPlanner(
        departure_window_tolerance_hrs=0.5,
        v2v_dynamic_headway_hrs=0.05,
    )
    train_dict = {t["id"]: t for t in trains}
    convoys = vc_planner.plan_convoys(
        solver_res["best_solution"]["train_sequence"],
        train_dict,
        solver_res["train_arrivals"],
    )
    plan = plan_from_solver_result(solver_res, trains, active_cargos, segments, convoys)
    _PLAN_CACHE[n_cargos] = (plan, opt_s, len(convoys))
    return plan, opt_s, len(convoys)


def _simulate(
    plan: Plan,
    settings: SimulationSettings,
    scenario: Scenario,
    metadata: dict,
    stress_train: Optional[str] = None,
    apply_headway_stress: bool = True,
) -> StoredRun:
    force_headway_s = settings.force_headway_s
    effective_plan = plan
    if force_headway_s is not None and apply_headway_stress:
        hw_hrs = force_headway_s / HRS
        # Align a same-corridor follower's ready_time to its leader when stressing headway
        # so the SimPy segment lock is actually tested at `force_headway_s`.
        by_seg: Dict[str, List[str]] = {}
        for tid in effective_plan.train_sequence:
            tr_obj = next(t for t in effective_plan.trains if t.id == tid)
            by_seg.setdefault(tr_obj.segment_id, []).append(tid)
        align_ready: Dict[str, float] = {}
        # Dashboard stress is network-wide. A Copilot proposal targets one corridor.
        affected = set()
        for segment_id, seg_trains in by_seg.items():
            if stress_train and stress_train not in seg_trains:
                continue
            affected.add(segment_id)
            if len(seg_trains) >= 2:
                follower_index = max(1, seg_trains.index(stress_train)) if stress_train in seg_trains else 1
                leader_id, follower_id = seg_trains[follower_index - 1:follower_index + 1]
                leader_ready = next(t.ready_time_hrs for t in effective_plan.trains if t.id == leader_id)
                align_ready[follower_id] = leader_ready
        updated_trains = [
            tr.model_copy(
                update={
                    "ready_time_hrs": align_ready[tr.id],
                    "yard_arrival_hrs": align_ready[tr.id] if tr.yard_arrival_hrs is not None else None,
                }
            )
            if tr.id in align_ready
            else tr
            for tr in effective_plan.trains
        ]
        scenario = replace(scenario, stressed_segments=tuple(sorted(set(scenario.stressed_segments) | affected)))
        effective_plan = effective_plan.model_copy(
            update={
                "trains": updated_trains,
                "segments": [
                    seg.model_copy(update={"safe_headway_hrs": hw_hrs}) if seg.id in affected else seg
                    for seg in effective_plan.segments
                ],
            }
        )

    tier1 = check_plan(effective_plan, Tier1Config())
    yard_params = YardParams() if settings.simulate_yard else YardParams.instant()
    hw_v2v_hrs = settings.v2v_headway_s / HRS

    t0 = time.perf_counter()
    sim_run = simulate_plan(
        plan=effective_plan,
        loco=settings.loco_type,
        yard=yard_params,
        v2v_headway_hrs=hw_v2v_hrs,
        scenario=scenario,
    )
    safety_cfg = SafetyConfig(v2v_headway_hrs=hw_v2v_hrs, stressed_segments=scenario.stressed_segments)

    if settings.mitigated and effective_plan.passenger_context is None:
        result_assessment = assess(sim_run, effective_plan, cfg=safety_cfg)
        out_run = result_assessment.mitigated
        events = result_assessment.events
        verdict = result_assessment.verdict
        delays = result_assessment.intervention_delay_s
    else:
        report = evaluate_safety(sim_run, effective_plan, cfg=safety_cfg)
        out_run = sim_run
        events = report.events
        verdict = "REJECT" if events else "ACCEPT"
        delays = {}

    sim_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    from .resource_validation import verify_run
    resource_report = verify_run(effective_plan, sim_run)
    if resource_report is not None:
        events = list(events)
        for conflict in resource_report["conflicts"]:
            events.append(SafetyEvent(conflict["kind"], conflict["resource_id"], tuple(conflict["trains"]),
                                      conflict["time_hrs"], 0.0, 0.0, 0.0))
        if resource_report["conflicts"] or resource_report["submitted_errors"] or not tier1.passed:
            verdict = "REJECT"
        elif verdict == "ACCEPT" and (resource_report["coverage_status"] != "complete_model" or resource_report["schedule_deviations"]):
            verdict = "DEGRADED"
    meta = {
        "loco_type": settings.loco_type,
        "simulate_yard": settings.simulate_yard,
        "stressed_segments": list(scenario.stressed_segments),
        "tier1_passed": tier1.passed,
        "tier1_elapsed_ms": round(tier1.elapsed_ms, 2),
        "tier2_elapsed_ms": sim_ms,
        **metadata,
    }

    payload = build_simulation_payload(
        sim_run=out_run,
        plan=effective_plan,
        safety_events=events,
        verdict=verdict,
        mitigated=settings.mitigated and effective_plan.passenger_context is None,
        intervention_delay_s=delays,
        dt_sample_s=settings.dt_sample_s,
        metadata=meta,
    )
    if resource_report is not None:
        from .passenger_telemetry import add_passenger_payload
        add_passenger_payload(payload, effective_plan, resource_report)
    run_id = uuid.uuid4().hex[:12]
    payload["run_id"] = run_id
    run = StoredRun(effective_plan, settings, scenario, metadata, out_run, payload)
    with _store_lock:
        _RUN_STORE[run_id] = run
        if len(_RUN_STORE) > MAX_CACHED_RUNS:
            _RUN_STORE.popitem(last=False)
    return run


def _reroute(plan: Plan, train_id: str, segment_id: str) -> Plan:
    train = next((t for t in plan.trains if t.id == train_id), None)
    if train is None:
        raise HTTPException(422, f"Train {train_id} is absent from the displayed run.")
    if segment_id not in {s.id for s in plan.segments}:
        raise HTTPException(422, f"Unknown corridor {segment_id} in the displayed run.")
    if train.segment_id == segment_id:
        return plan
    if plan.passenger_context is not None:
        raise HTTPException(422, "Passenger-aware v1 uses fixed routes; regenerate the schedule for a different resource path.")
    compatible = any(
        t.segment_id == segment_id and (t.origin, t.destination) == (train.origin, train.destination)
        for t in plan.trains
    )
    if not compatible:
        raise HTTPException(422, "The proposed corridor does not serve the train's origin and destination.")
    trains = [t.model_copy(update={"segment_id": segment_id}) if t.id == train_id else t for t in plan.trains]
    return plan.model_copy(update={"trains": trains})


def run_control_request(req: SimControlRequest) -> Tuple[str, dict]:
    if req.benchmark_corridor:
        from .benchmark import paired_plans
        if req.inject_breakdown or req.force_headway_s is not None or req.delay_hrs or req.reroute_train_id:
            raise HTTPException(422,'The paired benchmark uses frozen scenario settings. Disable manual stress or use the general simulation.')
        plan,comparison=paired_plans(req.benchmark_corridor,req.benchmark_scenario,req.use_stgnn)
        settings=SimulationSettings(loco_type='WAG_9',simulate_yard=False,mitigated=False,dt_sample_s=req.dt_sample_s)
        run=_simulate(plan,settings,Scenario(),{'benchmark':True,'corridor_name':comparison['corridor_name']})
        run.payload['benchmark']=comparison
        return run.payload['run_id'],run.payload
    if req.passenger_aware:
        from Module3.passenger.pipeline import solve_passenger
        cargos = fetch_actual_cargos_from_module2()[:req.n_cargos]
        trains = provision_fleet_for_corridors(cargos)
        segments = build_track_infrastructure(trains)
        started = time.perf_counter()
        result = solve_passenger(trains, cargos, segments, seed=req.passenger_seed, use_model=req.use_stgnn,
                                 cutoff=req.observation_cutoff_hrs, loco_type=req.loco_type)
        plan = plan_from_solver_result(result, trains, cargos, segments)
        opt_s, convoys_count = time.perf_counter()-started, 0
    else:
        plan, opt_s, convoys_count = _get_or_build_plan(req.n_cargos)

    if req.reroute_train_id and req.reroute_segment_id:
        plan = _reroute(plan, req.reroute_train_id, req.reroute_segment_id)

    breakdowns: Tuple[Breakdown, ...] = ()
    if req.inject_breakdown and plan.train_sequence:
        target = req.breakdown_train_id
        if target is None:
            # Prefer a leader train that has at least one follower on the same segment
            seg_counts: Dict[str, int] = {}
            t_seg = {t.id: t.segment_id for t in plan.trains}
            for tid in plan.train_sequence:
                seg_counts[t_seg[tid]] = seg_counts.get(t_seg[tid], 0) + 1
            target = next(
                (tid for tid in plan.train_sequence if seg_counts.get(t_seg[tid], 0) >= 2),
                plan.train_sequence[0],
            )
        if any(t.id == target for t in plan.trains):
            breakdowns = (
                Breakdown(
                    train_id=target,
                    at_km=req.breakdown_at_km,
                    duration_hrs=req.breakdown_duration_hrs,
                ),
            )

    delays: Tuple[Delay, ...] = ()
    if req.inject_delay_train_id and req.delay_hrs > 0.0:
        if any(t.id == req.inject_delay_train_id for t in plan.trains):
            delays = (Delay(train_id=req.inject_delay_train_id, hours=req.delay_hrs),)

    scenario = Scenario(name="ui_control", delays=delays, breakdowns=breakdowns)
    run = _simulate(plan, req, scenario, {
        "n_cargos": req.n_cargos,
        "convoys_formed": convoys_count,
        "optimizer_duration_s": opt_s,
        "inject_breakdown": req.inject_breakdown,
    })
    return run.payload["run_id"], run.payload


app = FastAPI(
    title="FreightOS Module 4 - Cognitive Digital Twin & Simulation Service",
    description="SimPy + Mesa Digital Twin with Geo-Mapped Replay and Live WebSocket Telemetry",
    version="1.0.0",
)

# Compress bulk replay frames for clients advertising gzip.
app.add_middleware(GZipMiddleware, minimum_size=4096, compresslevel=4)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    geo = get_network_geo()
    return {
        "status": "online",
        "network_source": geo.source,
        "stations_loaded": len(geo.stations),
        "sidings_loaded": len(geo.sidings),
        "cached_runs": len(_RUN_STORE),
    }


@app.get("/api/v1/sim/network")
def get_network() -> dict:
    geo = get_network_geo()
    return {
        "network_source": geo.source,
        "stations": geo.stations,
        "sidings": geo.sidings,
        "track_lines": geo.track_lines,
    }


@app.get('/api/v1/sim/benchmark-corridors')
def benchmark_corridors():
    from Module3.passenger.registry import catalog
    return {'corridors':catalog()}


@app.post("/api/v1/sim/run")
def run_simulation(req: SimControlRequest) -> dict:
    _, payload = run_control_request(req)
    return payload


@app.post("/api/v1/sim/plan")
def run_custom_plan(req: CustomPlanRequest) -> dict:
    return _simulate(req.plan, req, Scenario(), {"convoys_formed": len(req.plan.convoys)}).payload


@app.get("/api/v1/sim/runs/{run_id}")
def get_run(run_id: str) -> dict:
    return _lookup_run(run_id).payload


@app.get("/api/v1/sim/runs/{run_id}/context")
def get_run_context(run_id: str) -> dict:
    run = _lookup_run(run_id)
    keys = ("run_id", "network_source", "verdict", "trains", "corridors", "stations", "safety_events")
    passenger = run.payload.get("passenger")
    return {**{key: run.payload[key] for key in keys}, "cargos": [c.model_dump() for c in run.plan.cargos],
            "passenger": ({key: passenger[key] for key in ("coverage_status", "gaps", "forecast_status", "conflicts", "unscheduled_trains")}
                          if passenger is not None else None)}


@app.post("/execute-co-sim", response_model=RunValidationResult)
def execute_co_sim(req: SimRequest) -> RunValidationResult:
    source = _lookup_run(req.run_id)
    plan = _reroute(source.plan, req.train_agent, req.route_override)
    train_id = req.train_agent
    if req.wagons:
        raise HTTPException(422, "This plan models cargo allocations and has no individual wagon IDs.")
    if req.loco_type and req.loco_type != source.settings.loco_type:
        raise HTTPException(422, "Select the proposed locomotive in the dashboard and run the simulation again.")

    scenario = source.scenario
    if req.delay_hrs:
        # The simulator accepts one total delay per train.
        prior = sum(d.hours for d in scenario.delays if d.train_id == train_id)
        others = tuple(d for d in scenario.delays if d.train_id != train_id)
        scenario = replace(scenario, delays=others + (Delay(train_id, prior + req.delay_hrs),))
    if req.breakdown_at_km is not None:
        if any(b.train_id == train_id for b in scenario.breakdowns):
            raise HTTPException(422, "The run already has a breakdown on this train.")
        scenario = replace(scenario, breakdowns=scenario.breakdowns + (Breakdown(train_id, req.breakdown_at_km, 1.25),))

    settings = source.settings
    if req.force_headway_s is not None:
        if sum(t.segment_id == req.route_override for t in plan.trains) < 2:
            raise HTTPException(422, "A headway check requires a second train on the proposed corridor.")
        settings = settings.model_copy(update={"force_headway_s": req.force_headway_s})
    evaluated = _simulate(plan, settings, scenario, {
        **source.metadata, "source_run_id": req.run_id, "inject_breakdown": bool(scenario.breakdowns),
    }, stress_train=train_id, apply_headway_stress=req.force_headway_s is not None)
    payload = evaluated.payload
    events = payload["safety_events"]
    if train_id not in evaluated.result.arrivals_hrs:
        raise HTTPException(422, "The selected freight train is unscheduled; its cargo is deferred.")
    return RunValidationResult(
        run_id=req.run_id,
        evaluated_run_id=payload["run_id"],
        tier1_passed=payload["summary"]["tier1_passed"],
        verdict=payload["verdict"],
        headway_safety_violations=len(events),
        hazard_location=events[0]["location"] if events else None,
        estimated_arrival_time=evaluated.result.arrivals_hrs[train_id],
        delay_reduction_percentage=delay_reduction_pct(source.result, evaluated.result, plan, train_id),
        coverage_status=payload.get("passenger", {}).get("coverage_status", "not_assessed"),
        resource_conflicts=len(payload.get("passenger", {}).get("conflicts", [])),
    )


def _init_message(payload: dict) -> dict:
    """Builds the WebSocket initial state snapshot (everything except bulk frames)."""
    return {
        "type": "init",
        "run_id": payload["run_id"],
        "network_source": payload["network_source"],
        "verdict": payload["verdict"],
        "mitigated": payload["mitigated"],
        "time_range": payload["time_range"],
        "summary": payload["summary"],
        "corridors": payload["corridors"],
        "track_lines": payload["track_lines"],
        "stations": payload["stations"],
        "sidings": payload["sidings"],
        "trains": payload["trains"],
        "trips": payload["trips"],
        "safety_events": payload["safety_events"],
        "passenger": payload.get("passenger"),
        "benchmark": payload.get("benchmark"),
    }


async def _stream_session(websocket: WebSocket, initial_run_id: Optional[str] = None) -> None:
    await websocket.accept()

    if initial_run_id:
        try:
            payload = _lookup_run(initial_run_id).payload
        except HTTPException:
            await websocket.close(code=1008, reason="Simulation run unavailable")
            return
    else:
        _, payload = run_control_request(SimControlRequest())

    frames: List[dict] = payload["frames"]
    dt_s: float = payload["time_range"]["dt_s"] or 30.0
    state = {
        "idx": 0,
        "playing": True,
        "speed": 120.0,  # sim seconds per wall second
        "completed": False,
        "payload": payload,
        "frames": frames,
        "dt_s": dt_s,
    }

    await websocket.send_json(_init_message(payload))

    async def recv_controls() -> None:
        while True:
            msg = await websocket.receive_json()
            action = msg.get("action")
            if action == "pause":
                state["playing"] = False
            elif action == "play":
                if state["completed"] or state["idx"] >= len(state["frames"]):
                    state["idx"] = 0
                    state["completed"] = False
                state["playing"] = True
            elif action == "speed":
                spd = float(msg.get("speed", 120.0))
                state["speed"] = max(1.0, min(spd, 1200.0))
            elif action == "seek":
                target_t = float(msg.get("t", 0.0))
                frs = state["frames"]
                idx = next((i for i, fr in enumerate(frs) if fr["t"] >= target_t), max(len(frs) - 1, 0))
                state["idx"] = idx
                state["completed"] = False
                if frs:
                    fr = frs[idx]
                    await websocket.send_json({"type": "frame", "t": fr["t"], "events": fr["events"]})
            elif action == "restart":
                state["idx"] = 0
                state["completed"] = False
                state["playing"] = True
            elif action == "rerun":
                try:
                    params = SimControlRequest(**(msg.get("params") or {}))
                    _, new_payload = await asyncio.to_thread(run_control_request, params)
                except (HTTPException,ValidationError,ValueError) as exc:
                    detail=exc.detail if isinstance(exc,HTTPException) else str(exc)
                    await websocket.send_json({'type':'error','detail':detail})
                    continue
                state["payload"] = new_payload
                state["frames"] = new_payload["frames"]
                state["dt_s"] = new_payload["time_range"]["dt_s"] or 30.0
                state["idx"] = 0
                state["completed"] = False
                state["playing"] = True
                await websocket.send_json(_init_message(new_payload))

    recv_task = asyncio.create_task(recv_controls())
    try:
        while True:
            if recv_task.done():
                exc = recv_task.exception()
                if exc:
                    raise exc
                break

            frs = state["frames"]
            if state["playing"] and state["idx"] < len(frs):
                fr = frs[state["idx"]]
                await websocket.send_json({"type": "frame", "t": fr["t"], "events": fr["events"]})
                state["idx"] += 1
                if state["idx"] >= len(frs):
                    state["completed"] = True
                    state["playing"] = False
                    await websocket.send_json({"type": "complete", "t": fr["t"]})
                else:
                    next_t = frs[state["idx"]]["t"]
                    delta_sim = max(next_t - fr["t"], 1.0)
                    sleep_s = max(0.03, min(delta_sim / state["speed"], 0.5))
                    await asyncio.sleep(sleep_s)
            else:
                await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        pass
    finally:
        recv_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await recv_task


@app.websocket("/ws/sim")
async def ws_sim_default(websocket: WebSocket) -> None:
    await _stream_session(websocket)


@app.websocket("/ws/sim/{run_id}")
async def ws_sim_run(websocket: WebSocket, run_id: str) -> None:
    await _stream_session(websocket, initial_run_id=run_id)
