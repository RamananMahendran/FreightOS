"""The optimizer CLI and dashboard must consume identical route infrastructure."""
import httpx
import pytest
import simpy

from Module4 import api
from Module3 import run_module3 as cli
from Module4.schemas import Segment
from Module4.track import TrackSegment


def test_cli_and_dashboard_share_module1_segments(monkeypatch):
    batch = cli.fetch_actual_cargos_from_module2()[:30]
    pairs = sorted({(c["origin"], c["destination"]) for c in batch})
    assert len(pairs) == 3
    distances = {pair: 50 + i for i, pair in enumerate(pairs)}
    requests = []

    def route(client, url, *, json):
        pair = json["origin_station_id"], json["destination_station_id"]
        requests.append(pair)
        distance = distances[pair]
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "total_distance_km": distance, "path": [
                {"segment_distance_km": 10, "speed_limit_kmh": 40},
                {"segment_distance_km": distance - 10, "speed_limit_kmh": 80},
                {"segment_distance_km": 0, "speed_limit_kmh": 80},
            ],
        })

    monkeypatch.setattr(httpx.Client, "post", route)
    captured = []
    solver = cli.FreightHeuristicSolverImproved

    def capture_solver(**kwargs):
        captured.extend(Segment.model_validate(s) for s in kwargs["segments"])
        return solver(**kwargs)

    monkeypatch.setattr(cli, "FreightHeuristicSolverImproved", capture_solver)
    monkeypatch.setattr(cli, "fetch_actual_cargos_from_module2", lambda: batch)
    monkeypatch.setattr(api, "fetch_actual_cargos_from_module2", lambda: batch)
    monkeypatch.setattr(api, "_PLAN_CACHE", {})
    cli.main()
    payload = api.run_simulation(api.SimControlRequest(n_cargos=len(batch)))
    stored = api._lookup_run(payload["run_id"])
    plan = stored.plan
    assert {t.wagon_type for t in plan.trains} >= {"BCNHL", "BOXNHL"}
    for summary in payload["trains"]:
        if summary["wagon_type"] in {"BOXNHL", "BCNHL"}:
            assert summary["wagon_count"] == {"BOXNHL": 40, "BCNHL": 37}[summary["wagon_type"]]
            loaded = stored.result.trains[summary["train_id"]].load_tons > 0
            assert summary["resistance_model"] == (
                "loaded BOXN proxy" if loaded else "empty BOXNS (draft) proxy")
    assert plan.segments == captured
    assert len({s.id for s in captured}) == len(pairs)
    assert sorted(requests) == sorted(pairs * 2)
    for segment in plan.segments:
        train = next(t for t in plan.trains if t.segment_id == segment.id)
        distance = distances[train.origin, train.destination]
        assert segment.traversing_time_hrs == pytest.approx(10 / 40 + (distance - 10) / 80)
        track = TrackSegment.from_schema(simpy.Environment(), segment)
        assert track.length_m == distance * 1000
        assert track.v_limit_mps == pytest.approx(80 / 3.6)
        for run in stored.result.trains.values():
            if run.segment_id == segment.id:
                profile = run.profile
                assert profile.speed_at(profile.time_at_position(5000)) == pytest.approx(40 / 3.6)
                assert profile.speed_at(profile.time_at_position(20000)) == pytest.approx(80 / 3.6)

    # A new route for the same cargo count must invalidate the dashboard plan.
    distances[pairs[0]] += 5
    changed, _, _ = api._get_or_build_plan(len(batch))
    assert changed.segments != plan.segments
