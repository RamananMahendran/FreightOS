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
from pathlib import Path
import sys
import time
from typing import Dict, List, Literal, Optional, Tuple
import uuid

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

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
from .cosim import simulate_plan
from .geo import get_network_geo
from .kpi import SafetyConfig, delay_reduction_pct, evaluate_safety
from .moving_block import assess
from .params import YardParams
from .scenarios import Breakdown, Delay, LineClosure, Scenario
from .schemas import Plan, SimRequest, SimResult
from .telemetry import build_simulation_payload
from .tier1_checker import Tier1Config, check_plan

HRS = 3600.0
MAX_CACHED_RUNS = 16


class SimControlRequest(BaseModel):
    n_cargos: int = Field(default=30, ge=5, le=200)
    loco_type: Literal["WAG_9", "WAG_12B", "WDG_4D"] = "WAG_9"
    simulate_yard: bool = True
    mitigated: bool = True
    v2v_headway_s: float = Field(default=180.0, ge=10.0, le=1800.0)
    force_headway_s: Optional[float] = Field(default=None, ge=10.0, le=1800.0)
    inject_breakdown: bool = False
    breakdown_train_id: Optional[str] = None
    breakdown_at_km: float = Field(default=30.0, ge=1.0, le=300.0)
    breakdown_duration_hrs: float = Field(default=1.25, ge=0.05, le=4.0)
    inject_delay_train_id: Optional[str] = None
    delay_hrs: float = Field(default=0.0, ge=0.0, le=6.0)
    reroute_train_id: Optional[str] = None
    reroute_segment_id: Optional[str] = None
    dt_sample_s: float = Field(default=30.0, ge=5.0, le=300.0)


class CustomPlanRequest(BaseModel):
    plan: Plan
    loco_type: Literal["WAG_9", "WAG_12B", "WDG_4D"] = "WAG_9"
    simulate_yard: bool = True
    mitigated: bool = True
    v2v_headway_s: float = Field(default=180.0, ge=10.0, le=1800.0)
    dt_sample_s: float = Field(default=30.0, ge=5.0, le=300.0)


_PLAN_CACHE: Dict[int, Tuple[Plan, float, int]] = {}
_RUN_STORE: "OrderedDict[str, dict]" = OrderedDict()


def _store_run(run_id: str, payload: dict) -> None:
    _RUN_STORE[run_id] = payload
    _RUN_STORE.move_to_end(run_id)
    while len(_RUN_STORE) > MAX_CACHED_RUNS:
        _RUN_STORE.popitem(last=False)


def _get_or_build_plan(n_cargos: int) -> Tuple[Plan, float, int]:
    """Builds and caches Module 2 -> Module 3 GA+OPT Plan for `n_cargos`."""
    if n_cargos in _PLAN_CACHE:
        return _PLAN_CACHE[n_cargos]

    raw_cargos = fetch_actual_cargos_from_module2()
    active_cargos = raw_cargos[:n_cargos]
    trains = provision_fleet_for_corridors(active_cargos)
    # Disambiguate Module 3's `origin[:8]` segment_id when OSM_NODE_* IDs collide
    for t in trains:
        if t.get("segment_id") == "CORRIDOR_OSM_NODE_OSM_NODE":
            o_short = t["origin"].replace("OSM_NODE_", "")[-6:]
            d_short = t["destination"].replace("OSM_NODE_", "")[-6:]
            t["segment_id"] = f"CORRIDOR_{o_short}_{d_short}"
    segments = build_track_infrastructure(trains)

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


def _simulate_to_payload(
    plan: Plan,
    loco_type: str,
    simulate_yard: bool,
    mitigated: bool,
    v2v_headway_s: float,
    dt_sample_s: float,
    scenario: Optional[Scenario] = None,
    force_headway_s: Optional[float] = None,
    extra_meta: Optional[dict] = None,
) -> Tuple[str, dict]:
    effective_plan = plan
    if force_headway_s is not None:
        hw_hrs = force_headway_s / HRS
        # Align a same-corridor follower's ready_time to its leader when stressing headway
        # so the SimPy segment lock is actually tested at `force_headway_s`.
        by_seg: Dict[str, List[str]] = {}
        for tid in effective_plan.train_sequence:
            tr_obj = next(t for t in effective_plan.trains if t.id == tid)
            by_seg.setdefault(tr_obj.segment_id, []).append(tid)
        align_ready: Dict[str, float] = {}
        for seg_trains in by_seg.values():
            if len(seg_trains) >= 2:
                leader_id, follower_id = seg_trains[0], seg_trains[1]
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
        effective_plan = effective_plan.model_copy(
            update={
                "trains": updated_trains,
                "segments": [seg.model_copy(update={"safe_headway_hrs": hw_hrs}) for seg in effective_plan.segments],
            }
        )

    tier1 = check_plan(effective_plan, Tier1Config())
    yard_params = YardParams() if (simulate_yard and force_headway_s is None) else YardParams.instant()
    hw_v2v_hrs = (force_headway_s if force_headway_s is not None else v2v_headway_s) / HRS

    t0 = time.perf_counter()
    sim_run = simulate_plan(
        plan=effective_plan,
        loco=loco_type,
        yard=yard_params,
        v2v_headway_hrs=hw_v2v_hrs,
        scenario=scenario,
    )
    safety_cfg = SafetyConfig(v2v_headway_hrs=hw_v2v_hrs)

    if mitigated:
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
    meta = {
        "loco_type": loco_type,
        "simulate_yard": simulate_yard,
        "tier1_passed": tier1.passed,
        "tier1_elapsed_ms": round(tier1.elapsed_ms, 2),
        "tier2_elapsed_ms": sim_ms,
        **(extra_meta or {}),
    }

    payload = build_simulation_payload(
        sim_run=out_run,
        plan=effective_plan,
        safety_events=events,
        verdict=verdict,
        mitigated=mitigated,
        intervention_delay_s=delays,
        dt_sample_s=dt_sample_s,
        metadata=meta,
    )
    run_id = uuid.uuid4().hex[:12]
    payload["run_id"] = run_id
    _store_run(run_id, payload)
    return run_id, payload


def run_control_request(req: SimControlRequest) -> Tuple[str, dict]:
    plan, opt_s, convoys_count = _get_or_build_plan(req.n_cargos)

    if req.reroute_train_id and req.reroute_segment_id:
        trains_up = [
            tr.model_copy(update={"segment_id": req.reroute_segment_id}) if tr.id == req.reroute_train_id else tr
            for tr in plan.trains
        ]
        segs_up = list(plan.segments)
        if segs_up and not any(s.id == req.reroute_segment_id for s in segs_up):
            segs_up.append(segs_up[0].model_copy(update={"id": req.reroute_segment_id}))
        plan = plan.model_copy(update={"trains": trains_up, "segments": segs_up})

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

    scenario = Scenario(name="ui_control", delays=delays, breakdowns=breakdowns) if (delays or breakdowns) else None
    return _simulate_to_payload(
        plan=plan,
        loco_type=req.loco_type,
        simulate_yard=req.simulate_yard,
        mitigated=req.mitigated,
        v2v_headway_s=req.v2v_headway_s,
        dt_sample_s=req.dt_sample_s,
        scenario=scenario,
        force_headway_s=req.force_headway_s,
        extra_meta={
            "n_cargos": req.n_cargos,
            "convoys_formed": convoys_count,
            "optimizer_duration_s": opt_s,
            "inject_breakdown": req.inject_breakdown,
        },
    )


app = FastAPI(
    title="FreightOS Module 4 - Cognitive Digital Twin & Simulation Service",
    description="SimPy + Mesa Digital Twin with Geo-Mapped Replay and Live WebSocket Telemetry",
    version="1.0.0",
)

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


@app.post("/api/v1/sim/run")
def run_simulation(req: SimControlRequest) -> dict:
    _, payload = run_control_request(req)
    return payload


@app.post("/api/v1/sim/plan")
def run_custom_plan(req: CustomPlanRequest) -> dict:
    _, payload = _simulate_to_payload(
        plan=req.plan,
        loco_type=req.loco_type,
        simulate_yard=req.simulate_yard,
        mitigated=req.mitigated,
        v2v_headway_s=req.v2v_headway_s,
        dt_sample_s=req.dt_sample_s,
        extra_meta={"convoys_formed": len(req.plan.convoys)},
    )
    return payload


@app.get("/api/v1/sim/runs/{run_id}")
def get_run(run_id: str) -> dict:
    if run_id not in _RUN_STORE:
        raise HTTPException(status_code=404, detail=f"Simulation run '{run_id}' not found.")
    return _RUN_STORE[run_id]


@app.post("/execute-co-sim", response_model=SimResult)
def execute_co_sim(req: SimRequest) -> SimResult:
    """Gatekeeper HTTP endpoint matching FreightOS Master Spec Section 6.7 / yet_to_do.txt #1."""
    plan, _, _ = _get_or_build_plan(30)
    # Apply route_override onto target train if present; otherwise evaluate full active plan
    trains_updated = []
    found = False
    for tr in plan.trains:
        if tr.id == req.train_agent:
            found = True
            trains_updated.append(tr.model_copy(update={"segment_id": req.route_override or tr.segment_id}))
        else:
            trains_updated.append(tr)

    segments_updated = list(plan.segments)
    if req.route_override and not any(s.id == req.route_override for s in segments_updated):
        segments_updated.append(segments_updated[0].model_copy(update={"id": req.route_override}))

    eval_plan = plan.model_copy(update={"trains": trains_updated, "segments": segments_updated})
    baseline_run = simulate_plan(plan, loco="WAG_9", yard=YardParams())
    proposed_run = simulate_plan(eval_plan, loco="WAG_9", yard=YardParams(), v2v_headway_hrs=0.05)
    assessment = assess(proposed_run, eval_plan)

    target_id = req.train_agent if found else eval_plan.train_sequence[0]
    eta = assessment.mitigated.arrivals_hrs.get(target_id, 0.0)
    delay_red = delay_reduction_pct(baseline_run, assessment.mitigated, eval_plan, train_id=target_id if found else None)
    return SimResult(
        headway_safety_violations=assessment.violation_count,
        hazard_location=assessment.hazard_location,
        delay_reduction_percentage=round(delay_red, 2),
        estimated_arrival_time=round(eta, 2),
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
    }


async def _stream_session(websocket: WebSocket, initial_run_id: Optional[str] = None) -> None:
    await websocket.accept()

    if initial_run_id and initial_run_id in _RUN_STORE:
        payload = _RUN_STORE[initial_run_id]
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
                params = SimControlRequest(**(msg.get("params") or {}))
                _, new_payload = await asyncio.to_thread(run_control_request, params)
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
