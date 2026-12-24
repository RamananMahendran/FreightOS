"""Unit and integration tests for Module 5 Graph-RAG, Intent Grounding, and Two-Gate Gatekeeper."""
from __future__ import annotations

import asyncio
from fastapi.testclient import TestClient
import httpx
import pytest

from Module4.api import app as module4_app
from Module5.api import app as module5_app, _gatekeeper
from Module5.gatekeeper import GatekeeperService
from Module5.graph_rag import GraphRAGEngine, is_readonly_cypher
from Module5.intent_parser import IntentParser


def test_readonly_cypher_guard():
    assert is_readonly_cypher("MATCH (s:Station) RETURN s.id, s.name LIMIT 10")
    assert not is_readonly_cypher("CREATE (s:Station {id: 'FAKE'})")
    assert not is_readonly_cypher("MATCH (s:Station) DELETE s")
    assert not is_readonly_cypher("MERGE (a)-[:TrackSegment]->(b)")
    assert not is_readonly_cypher("MATCH (a) SET a.name = 'X'")


def test_graph_rag_retrieval_and_shortest_path():
    rag = GraphRAGEngine()
    ctx = rag.load_context(n_cargos=30)
    assert len(ctx.trains) >= 6
    assert "Coal" in ctx.commodities

    ans, backend, cypher, facts, _ = asyncio.run(
        rag.answer_query("Which corridors ship Coal and what is the energy rate for WAG-12B?", use_llm=False)
    )
    assert backend == "grounded_fallback"
    assert len(facts) >= 1
    assert "Coal" in ans or any("Coal" in f.content for f in facts)

    # Named station shortest-path query over Chennai freight_network
    named = [s["name"] for s in ctx.stations_by_id.values() if s.get("name") and len(s["name"]) >= 5]
    if len(named) >= 2:
        q = f"What is the rail route between {named[0]} and {named[1]}?"
        _, cypher2, _facts = None, *rag.retrieve(q, ctx, use_embeddings=False)
        assert cypher2 is not None and "shortestPath" in cypher2


def test_intent_parser_extracts_and_blocks_hallucinations():
    rag = GraphRAGEngine()
    ctx = rag.load_context(n_cargos=30)
    parser = IntentParser()

    # Informational query
    q_res = asyncio.run(parser.parse("Show active trains and corridors", ctx, use_llm=False))
    assert not q_res.is_action_command
    assert not q_res.requires_confirmation

    # Valid reroute command
    valid_tid = sorted(ctx.trains.keys())[0]
    r_res = asyncio.run(
        parser.parse(f"Reroute {valid_tid} via CORRIDOR_BYPASS_B with wagons W1, W2", ctx, use_llm=False)
    )
    assert r_res.is_action_command
    assert r_res.action_type == "reroute"
    assert r_res.target_train_id == valid_tid
    assert r_res.proposed_route_id == "CORRIDOR_BYPASS_B"
    assert r_res.allocated_wagons == ["W1", "W2"]
    assert not r_res.grounding_valid
    assert r_res.requires_confirmation

    # Hallucinated train ID
    fake_res = asyncio.run(
        parser.parse("Reroute TRAIN_FAKE_999 via CORRIDOR_BYPASS_B", ctx, use_llm=False)
    )
    assert fake_res.is_action_command
    assert not fake_res.grounding_valid
    assert any("TRAIN_FAKE_999" in err for err in fake_res.grounding_errors)

    # Breakdown & headway check extraction
    bk_res = asyncio.run(
        parser.parse(f"Simulate breakdown on {valid_tid} at km 30", ctx, use_llm=False)
    )
    assert bk_res.action_type == "breakdown_test"
    assert bk_res.breakdown_at_km == 30.0
    assert bk_res.grounding_valid

    hw_res = asyncio.run(
        parser.parse(f"Check 30s headway stress on {valid_tid}", ctx, use_llm=False)
    )
    assert hw_res.action_type == "headway_check"
    assert hw_res.force_headway_s == 30.0


def test_gatekeeper_two_gate_contract_and_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr("Module5.gatekeeper.AUDIT_LOG_PATH", tmp_path / "audit.jsonl")
    # Wire Module 5 Gatekeeper directly to Module 4 FastAPI via ASGI transport
    _gatekeeper.http_transport = httpx.ASGITransport(app=module4_app)
    try:
        client = TestClient(module5_app)

        sim = TestClient(module4_app)
        source = sim.post("/api/v1/sim/run", json={"n_cargos": 30}).json()
        run_id = source["run_id"]
        r_ctx = client.get("/api/v1/copilot/context")
        assert r_ctx.status_code == 200
        trains = source["trains"]
        assert len(trains) >= 6
        tid = trains[0]["train_id"]
        seg = trains[0]["segment_id"]

        # Chat endpoint: query mode
        r_q = client.post(
            "/api/v1/copilot/chat",
            json={"query": "What is the WAG-9 traction tariff?", "use_llm": False},
        )
        assert r_q.status_code == 200
        assert r_q.json()["mode"] == "query"
        assert "WAG-9" in r_q.json()["answer"] or len(r_q.json()["retrieved_context"]) > 0

        # Chat endpoint: action proposal mode
        r_act = client.post(
            "/api/v1/copilot/chat",
            json={"query": f"Reroute {tid} via {seg}", "run_id": run_id, "use_llm": False},
        )
        assert r_act.status_code == 200
        assert r_act.json()["mode"] == "action_proposal"
        assert r_act.json()["parsed_intent"]["grounding_valid"] is True

        # Gate 1 BLOCKS unconfirmed command with HTTP 422
        r_g1 = client.post(
            "/api/v1/triage-validation",
            json={
                "operator_id": "OP_01",
                "run_id": run_id,
                "command_intent": f"Reroute {tid} via {seg}",
                "target_train_id": tid,
                "proposed_route_id": seg,
                "allocated_wagons": ["W10"],
                "operator_confirmed_intent": False,
            },
        )
        assert r_g1.status_code == 422

        # Anti-hallucination filter BLOCKS nonexistent train even if operator confirmed
        r_hal = client.post(
            "/api/v1/triage-validation",
            json={
                "operator_id": "OP_01",
                "run_id": run_id,
                "command_intent": "Reroute TRAIN_NONEXISTENT_99 via CORRIDOR_BYPASS_B",
                "target_train_id": "TRAIN_NONEXISTENT_99",
                "proposed_route_id": "CORRIDOR_BYPASS_B",
                "allocated_wagons": [],
                "operator_confirmed_intent": True,
            },
        )
        assert r_hal.status_code == 200
        assert r_hal.json()["status"] == "REJECTED_HALLUCINATION"

        # Gate 1 + Gate 2 APPROVED_FOR_DISPATCH on safe reroute
        r_ok = client.post(
            "/api/v1/triage-validation",
            json={
                "operator_id": "OP_01",
                "run_id": run_id,
                "command_intent": f"Reroute {tid} via {seg}",
                "target_train_id": tid,
                "proposed_route_id": seg,
                "allocated_wagons": [],
                "operator_confirmed_intent": True,
            },
        )
        assert r_ok.status_code == 200
        ok_data = r_ok.json()
        assert ok_data["status"] == "APPROVED_FOR_DISPATCH"
        assert ok_data["gate1_confirmed"] is True
        assert ok_data["gate2_passed"] is True
        assert ok_data["kpis"]["headway_safety_violations"] == 0

        # Gate 2 REJECTED_BY_SIMULATOR on unsafe 30s headway stress
        r_rej = client.post(
            "/api/v1/triage-validation",
            json={
                "operator_id": "OP_01",
                "run_id": run_id,
                "command_intent": f"Check 30s headway stress on {tid}",
                "target_train_id": tid,
                "proposed_route_id": seg,
                "allocated_wagons": [],
                "operator_confirmed_intent": True,
                "action_type": "headway_check",
                "force_headway_s": 30.0,
            },
        )
        assert r_rej.status_code == 200
        rej_data = r_rej.json()
        assert rej_data["status"] == "REJECTED_BY_SIMULATOR"
        assert rej_data["gate2_passed"] is False
        assert rej_data["kpis"]["headway_safety_violations"] >= 1
        stress = sim.get(f"/api/v1/sim/runs/{rej_data['evaluated_run_id']}").json()
        assert stress["summary"]["stressed_segments"] == [seg]
        assert all(e["segment_id"] == seg for e in stress["safety_events"])
        assert sim.get(f"/api/v1/sim/runs/{run_id}").json() == source

        # Audit log captured all 3 confirmed evaluations
        r_aud = client.get("/api/v1/copilot/audit")
        assert r_aud.status_code == 200
        assert len(r_aud.json()) >= 3
    finally:
        _gatekeeper.http_transport = None


def test_gatekeeper_returns_503_when_module4_unreachable():
    gk = GatekeeperService(
        simulator_url="http://127.0.0.1:59999/execute-co-sim",
        module4_base_url="http://127.0.0.1:59999",
    )
    ctx = gk.rag.load_context(n_cargos=30)
    tid = sorted(ctx.trains.keys())[0]
    seg = ctx.trains[tid]["segment_id"]

    from fastapi import HTTPException
    from Module5.schemas import CopilotCommandPayload

    payload = CopilotCommandPayload(
        operator_id="OP_TEST",
        run_id="aabbccddeeff",
        command_intent=f"Reroute {tid} via {seg}",
        target_train_id=tid,
        proposed_route_id=seg,
        operator_confirmed_intent=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(gk.validate(payload))
    assert exc_info.value.status_code == 503

def test_copilot_validates_and_replays_displayed_nondefault_run(monkeypatch, tmp_path):
    sim = TestClient(module4_app)
    copilot = TestClient(module5_app)
    monkeypatch.setattr(_gatekeeper, "http_transport", httpx.ASGITransport(app=module4_app))
    monkeypatch.setattr("Module5.gatekeeper.AUDIT_LOG_PATH", tmp_path / "audit.jsonl")

    source = sim.post("/api/v1/sim/run", json={
        "n_cargos": 75, "loco_type": "WDG_4D", "simulate_yard": False, "mitigated": False,
        "v2v_headway_s": 240, "dt_sample_s": 60,
    }).json()
    # Same cargo count, different run and settings: a cargo-count lookup cannot distinguish them.
    other = sim.post("/api/v1/sim/run", json={"n_cargos": 75, "loco_type": "WAG_12B"}).json()
    target = source["trains"][-1]
    tid = target["train_id"]
    query = f"Hold {tid} for 2 hours"
    chat = copilot.post("/api/v1/copilot/chat", json={
        "query": query, "run_id": source["run_id"], "use_llm": False,
    })
    assert chat.status_code == 200, chat.text
    proposal = chat.json()["parsed_intent"]
    assert proposal["grounding_valid"] and proposal["run_id"] == source["run_id"]
    assert proposal["loco_type"] == "WDG_4D"
    request = {
        "run_id": proposal["run_id"], "operator_id": "OP_TEST", "command_intent": query,
        "target_train_id": tid, "proposed_route_id": proposal["proposed_route_id"],
        "action_type": proposal["action_type"], "delay_hrs": proposal["delay_hrs"],
        "loco_type": proposal["loco_type"],
        "operator_confirmed_intent": True,
    }
    response = copilot.post("/api/v1/triage-validation", json=request)
    assert response.status_code == 200, response.text
    decision = response.json()
    assert decision["run_id"] == source["run_id"]
    replay = sim.get(f"/api/v1/sim/runs/{decision['evaluated_run_id']}").json()
    assert replay["run_id"] not in (source["run_id"], other["run_id"])
    assert replay["summary"]["source_run_id"] == source["run_id"]
    assert replay["summary"]["n_cargos"] == 75
    assert replay["summary"]["loco_type"] == "WDG_4D"
    assert replay["summary"]["simulate_yard"] is False and replay["mitigated"] is False
    assert replay["time_range"]["dt_s"] == source["time_range"]["dt_s"]
    assert [t["train_id"] for t in replay["trains"]] == [t["train_id"] for t in source["trains"]]
    moved = next(t for t in replay["trains"] if t["train_id"] == tid)
    assert moved["ready_hrs"] == pytest.approx(target["ready_hrs"] + 2)
    assert decision["kpis"]["new_eta"] == pytest.approx(moved["arrive_hrs"], abs=0.006)
    assert decision["gate2_passed"] == (replay["verdict"] == "ACCEPT" and replay["summary"]["tier1_passed"])
    audit = copilot.get("/api/v1/copilot/audit").json()[0]
    assert (audit["run_id"], audit["evaluated_run_id"]) == (source["run_id"], replay["run_id"])
    assert sim.get(f"/api/v1/sim/runs/{source['run_id']}").json()["trains"] == source["trains"]

    for override in ({"target_train_id": "TRAIN_UNKNOWN"}, {"proposed_route_id": "BYPASS_UNKNOWN"},
                     {"allocated_wagons": ["W99"]}):
        rejection = copilot.post("/api/v1/triage-validation", json={**request, **override}).json()
        assert not rejection["gate2_passed"] and rejection["evaluated_run_id"] is None
    expired = copilot.post("/api/v1/triage-validation", json={**request, "run_id": "ffffffffffff"})
    assert expired.status_code == 404
    missing = copilot.post("/api/v1/triage-validation", json={k: v for k, v in request.items() if k != "run_id"})
    assert missing.status_code == 422

@pytest.mark.parametrize("change, expected_code", [
    ({"coverage_status": "incomplete"}, 200),
    ({"resource_conflicts": 1}, 200),
    ({"tier1_passed": False}, 200),
    ({"verdict": "DEGRADED"}, 200),
    ({"run_id": "000000000000"}, 502),
    ({"headway_safety_violations": None}, 502),
])
def test_gatekeeper_requires_complete_verdict_for_source_run(change, expected_code, monkeypatch, tmp_path):
    run_id = "0123456789ab"
    result = {
        "run_id": run_id, "evaluated_run_id": "1123456789ab", "tier1_passed": True,
        "verdict": "ACCEPT", "headway_safety_violations": 0, "estimated_arrival_time": 2.0,
        "delay_reduction_percentage": 0.0, **change,
    }
    # Omit missing fields from the simulated HTTP response.
    result = {k: v for k, v in result.items() if v is not None}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=result))
    monkeypatch.setattr(_gatekeeper, "http_transport", transport)
    monkeypatch.setattr("Module5.gatekeeper.AUDIT_LOG_PATH", tmp_path / "audit.jsonl")
    response = TestClient(module5_app).post("/api/v1/triage-validation", json={
        "run_id": run_id, "operator_id": "OP_TEST", "command_intent": "Validate dispatch of T1",
        "target_train_id": "T1", "proposed_route_id": "CORRIDOR_MAIN", "operator_confirmed_intent": True,
    })
    assert response.status_code == expected_code
    if expected_code == 200:
        assert response.json()["status"] == "REJECTED_BY_SIMULATOR"
        assert response.json()["gate2_passed"] is False
