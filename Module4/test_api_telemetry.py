"""Unit and integration tests for Module 4 geo-mapping, telemetry emitter, and FastAPI/WebSocket API."""
from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from Module4.api import app
from Module4.conftest import SEGMENTS, make_plan
from Module4.cosim import simulate_plan
from Module4.geo import FreightNetworkGeo, get_network_geo
from Module4.kpi import SafetyConfig, evaluate_safety
from Module4.moving_block import assess
from Module4.params import YardParams
from Module4.scenarios import Breakdown, Scenario
from Module4.schemas import Plan
from Module4.telemetry import build_simulation_payload


def test_geo_resolves_real_chennai_corridors_and_synthetic():
    geo = get_network_geo()
    assert len(geo.stations) >= 5
    # Real OSM pair from Module2/data/forecasted_cargos.json
    g_real = geo.resolve_corridor("OSM_NODE_261716087", "OSM_NODE_5311732620", "CORRIDOR_REAL")
    assert len(g_real.path) > 10
    assert g_real.total_geo_m > 5_000
    lon0, lat0 = g_real.interpolate(0.0)
    lon1, lat1 = g_real.interpolate(1.0)
    assert (lon0, lat0) == g_real.origin_coord
    assert (lon1, lat1) == g_real.dest_coord

    # Synthetic corridor fallback (unit-test style IDs)
    g_syn = geo.resolve_corridor("SYN_A", "SYN_B", "CORRIDOR_SYN")
    assert len(g_syn.path) >= 10
    assert 79.0 < g_syn.origin_coord[0] < 81.0
    assert 12.0 < g_syn.origin_coord[1] < 14.0


def test_telemetry_captures_yard_siding_running_and_violation_states():
    plan = Plan(
        trains=[
            {"id": "T0", "origin": "A", "destination": "B", "ready_time_hrs": 0.0, "max_capacity_tons": 2600},
            {"id": "T1", "origin": "A", "destination": "B", "ready_time_hrs": 0.0, "max_capacity_tons": 2600},
        ],
        cargos=[
            {"id": "C0", "origin": "A", "destination": "B", "weight": 2000, "priority": 0.5, "due_date_offset_hrs": 5.0},
            {"id": "C1", "origin": "A", "destination": "B", "weight": 2000, "priority": 0.5, "due_date_offset_hrs": 5.0},
        ],
        segments=SEGMENTS,
        train_sequence=["T0", "T1"],
        allocation={"C0": "T0", "C1": "T1"},
        convoys=[{"convoy_id": "V1", "leader_train": "T0", "follower_trains": ["T1"]}],
    )
    # 30s V2V headway triggers DEPARTURE_CLEARANCE; YardParams causes dwelling + waiting_siding
    sim_run = simulate_plan(plan, loco="WAG_9", yard=YardParams(), v2v_headway_hrs=30.0 / 3600.0)
    a = assess(sim_run, plan, SafetyConfig(v2v_headway_hrs=30.0 / 3600.0))
    payload = build_simulation_payload(
        sim_run=a.mitigated,
        plan=plan,
        safety_events=a.events,
        verdict=a.verdict,
        mitigated=True,
        intervention_delay_s=a.intervention_delay_s,
        dt_sample_s=30.0,
    )
    states_seen = {ev["state"] for fr in payload["frames"] for ev in fr["events"]}
    assert "dwelling" in states_seen
    assert "running" in states_seen
    assert "arrived" in states_seen
    assert any(ev["violation"] for fr in payload["frames"] for ev in fr["events"])
    assert len(payload["safety_events"]) >= 1
    assert any(tr["violation"] for tr in payload["trips"])


def test_telemetry_flags_unmitigated_breakdown_collision():
    plan = make_plan()
    sim_run = simulate_plan(
        plan,
        loco="WAG_9",
        yard=YardParams.instant(),
        scenario=Scenario(breakdowns=(Breakdown(train_id="T1", at_km=40.0, duration_hrs=0.6),)),
    )
    rep = evaluate_safety(sim_run, plan)
    payload = build_simulation_payload(
        sim_run=sim_run,
        plan=plan,
        safety_events=rep.events,
        verdict="REJECT" if rep.events else "ACCEPT",
        mitigated=False,
        dt_sample_s=30.0,
    )
    states_seen = {ev["state"] for fr in payload["frames"] for ev in fr["events"]}
    assert "dwelling" in states_seen  # breakdown stall
    assert len(payload["safety_events"]) >= 1
    assert payload["verdict"] == "REJECT"


def test_fastapi_endpoints_and_websocket_stream():
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "online"

    r_net = client.get("/api/v1/sim/network")
    assert r_net.status_code == 200
    assert len(r_net.json()["stations"]) >= 5

    # Run default pipeline via REST
    r_run = client.post("/api/v1/sim/run", json={"n_cargos": 30, "loco_type": "WAG_9", "mitigated": True})
    assert r_run.status_code == 200
    data = r_run.json()
    run_id = data["run_id"]
    assert data["verdict"] == "ACCEPT"
    assert data["summary"]["trains_count"] >= 6
    assert len(data["corridors"]) >= 3
    assert len(data["trips"]) >= 6
    assert len(data["frames"]) > 10

    # Run unmitigated + breakdown to verify red violations appear
    r_unmit = client.post(
        "/api/v1/sim/run",
        json={"n_cargos": 30, "loco_type": "WAG_9", "mitigated": False, "inject_breakdown": True},
    )
    assert r_unmit.status_code == 200
    d_unmit = r_unmit.json()
    assert d_unmit["summary"]["safety_violations"] >= 1
    assert d_unmit["verdict"] == "REJECT"

    # 30s Headway Stress triggers departure clearance / headway violation
    r_hw = client.post(
        "/api/v1/sim/run",
        json={"n_cargos": 30, "loco_type": "WAG_9", "mitigated": True, "force_headway_s": 30},
    )
    assert r_hw.status_code == 200
    assert r_hw.json()["summary"]["safety_violations"] >= 1
    assert r_hw.json()["verdict"] == "REJECT"

    # Gatekeeper contract endpoint
    r_gk = client.post(
        "/execute-co-sim",
        json={
            "run_id": run_id,
            "train_agent": data["trains"][0]["train_id"],
            "route_override": data["trains"][0]["segment_id"],
            "wagons": [],
            "max_sim_seconds": 20,
        },
    )
    assert r_gk.status_code == 200
    gk = r_gk.json()
    assert "headway_safety_violations" in gk
    assert "estimated_arrival_time" in gk

    # WebSocket live stream + playback controls
    with client.websocket_connect(f"/ws/sim/{run_id}") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "init"
        assert init_msg["run_id"] == run_id

        frame_msg = ws.receive_json()
        assert frame_msg["type"] == "frame"
        assert len(frame_msg["events"]) == data["summary"]["trains_count"]
        ev0 = frame_msg["events"][0]
        for key in ("t", "train_id", "lat", "lon", "segment_id", "state", "speed", "violation"):
            assert key in ev0

        ws.send_json({"action": "pause"})
        ws.send_json({"action": "speed", "speed": 240.0})
        ws.send_json({"action": "seek", "t": data["time_range"]["min_s"] + 600.0})
        seek_frame = ws.receive_json()
        while seek_frame["type"] == "frame" and seek_frame["t"] < data["time_range"]["min_s"] + 500.0:
            seek_frame = ws.receive_json()
        assert seek_frame["type"] == "frame"
        assert seek_frame["t"] >= data["time_range"]["min_s"] + 500.0

        ws.send_json({"action": "rerun", "params": {"n_cargos": 30, "mitigated": False, "inject_breakdown": True}})
        rerun_init = ws.receive_json()
        while rerun_init["type"] != "init":
            rerun_init = ws.receive_json()
        assert rerun_init["verdict"] == "REJECT"
        assert len(rerun_init["safety_events"]) >= 1

    # Fetch cached run and test custom plan endpoint
    r_cached = client.get(f"/api/v1/sim/runs/{run_id}")
    assert r_cached.status_code == 200
    assert r_cached.json()["run_id"] == run_id

    custom_plan = make_plan().model_dump()
    r_plan = client.post("/api/v1/sim/plan", json={"plan": custom_plan, "loco_type": "WAG_12B"})
    assert r_plan.status_code == 200
    assert r_plan.json()["summary"]["trains_count"] == 2
