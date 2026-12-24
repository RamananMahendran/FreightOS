"""Run the built dashboard in Chrome against isolated local M4/M5 servers."""
from contextlib import contextmanager
from hashlib import sha256
import gzip
from threading import Thread
import uvicorn
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:5173"
RUNS = "/api/v1/sim/runs/"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "submission" / "latest"


sys.path.insert(0, str(ROOT))
from Module4 import api as simulator


@contextmanager
def servers(audit):
    processes = []
    for port in (8004, 8005, 5173):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    env = dict(os.environ, FREIGHTOS_AUDIT_PATH=str(audit), PYTHONUTF8="1",
               MODULE4_BASE_URL="http://127.0.0.1:8004",
               SIMULATOR_ENGINE_URL="http://127.0.0.1:8004/execute-co-sim")
    server = uvicorn.Server(uvicorn.Config(simulator.app, host="127.0.0.1", port=8004, log_level="warning"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for module, port in [(5, 8005)]:
            processes.append(subprocess.Popen([
                sys.executable, "-B", "-m", "uvicorn", f"Module{module}.api:app",
                "--port", str(port), "--host", "127.0.0.1", "--log-level", "warning",
            ], cwd=ROOT, env=env))
        processes.append(subprocess.Popen([
            "node", "node_modules/vite/bin/vite.js", "preview", "--host", "127.0.0.1",
            "--port", "5173", "--strictPort",
        ], cwd=ROOT / "frontend", env=env))
        for url in ["http://127.0.0.1:8004/health", "http://127.0.0.1:8005/health", BASE]:
            for _ in range(60):
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError("Local service exited")
                try:
                    with urlopen(url, timeout=5) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError(url)
        yield
    finally:
        for p in reversed(processes):
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=10)
        server.should_exit = True
        thread.join(timeout=10)


def check(page, audit):
    page.set_default_timeout(90000)
    errors, reruns = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda req: reruns.append(req.url) if req.url.endswith("/sim/run") else None)
    page.on("websocket", lambda ws: ws.on("framesent", lambda data:
            reruns.append(data) if '"rerun"' in str(data) else None))

    def button(name):
        return page.get_by_role("button", name=name, exact=True).last

    def stored(key):
        # Independent copy of the actual simulator cache, before browser replay.
        return json.loads(json.dumps(simulator.get_run(key)))

    def capture(name, locator):
        locator.scroll_into_view_if_needed()
        page.screenshot(path=OUT / (name + ".png"), animations="disabled")

    page.goto(BASE, wait_until="domcontentloaded")
    displayed = page.get_by_test_id("displayed-run")
    initial = displayed.inner_text()
    button("60 units").click()
    page.select_option("#loco-select", "WAG_12B")
    page.get_by_text("Yard Loading & Dwell", exact=True).click()
    button("Run Digital Twin").click()
    expect(displayed).not_to_have_text(initial, timeout=60000)
    source_id = displayed.inner_text()
    page.get_by_title("Pause", exact=True).click()
    source = stored(source_id)
    assert source["summary"]["n_cargos"] == 60 and not source["summary"]["simulate_yard"]
    assert source["summary"]["loco_type"] == "WAG_12B" and source["mitigated"]
    assert source["verdict"] == "ACCEPT", source["safety_events"][:1]
    assert len(reruns) == 1
    fleet = source["trains"]
    target = next(t for t in reversed(fleet) if sum(
        x["segment_id"] == t["segment_id"] for x in fleet) == 2)
    tid = target["train_id"]
    print("Source", source_id, tid, flush=True)
    capture("01-source", displayed)
    button("Safe Copilot").click()
    page.locator("#copilot-use-llm").uncheck()
    decisions = []
    for i, query in enumerate([f"Hold {tid} for 2 hours", f"Test headway of 10 seconds for {tid}"]):
        page.locator("#copilot-query-input").fill(query)
        with page.expect_response(BASE + "/api/v1/copilot/chat") as chat:
            button("Send to Copilot").click()
        intent = chat.value.json()["parsed_intent"]
        assert intent["grounding_valid"] and intent["run_id"] == source_id
        assert intent["target_train_id"] == tid and intent["loco_type"] == "WAG_12B"
        assert intent["proposed_route_id"] == target["segment_id"]
        assert (intent["force_headway_s"] == 10 if i else intent["delay_hrs"] == 2)
        endpoint = BASE + "/api/v1/triage-validation"
        if not i:
            with page.expect_response(endpoint) as blocked:
                button("Test Unconfirmed").click()
            assert blocked.value.status == 422
            expect(page.get_by_text("HTTP 422:", exact=False)).to_be_visible()
            assert not audit.exists() or not audit.read_text().strip()
        with page.expect_response(endpoint) as response:
            button("Confirm & Run Gate 2").click()
        d = response.value.json()
        print(d, flush=True)
        assert response.value.ok and d["gate1_confirmed"] and d["run_id"] == source_id
        assert d["status"] == ("REJECTED_BY_SIMULATOR" if i else "APPROVED_FOR_DISPATCH")
        assert d["gate2_passed"] == (i == 0)
        expect(page.get_by_text(d["audit_id"], exact=True)).to_be_visible()
        with page.expect_response(BASE + "/api/v1/copilot/audit") as log:
            button("View audit record").click()
        record = next(row for row in log.value.json() if row["audit_id"] == d["audit_id"])
        assert record == json.loads(audit.read_text(encoding="utf8").splitlines()[-1])
        assert record["command_intent"] == query and record["target_train_id"] == tid
        for key in ("run_id", "evaluated_run_id", "status", "gate1_confirmed", "gate2_passed", "kpis"):
            assert record[key] == d[key]
        card = page.get_by_test_id("audit-record").last
        expect(card).to_contain_text(d["audit_id"])
        capture("03-rejected" if i else "02-approved", card)
        result = stored(d["evaluated_run_id"])
        original = simulator._lookup_run(source_id)
        candidate = simulator._lookup_run(d["evaluated_run_id"])
        assert candidate.plan.allocation == original.plan.allocation
        assert candidate.plan.train_sequence == original.plan.train_sequence
        assert candidate.plan.cargos == original.plan.cargos
        assert [s for s in candidate.plan.segments if s.id != target["segment_id"]] == [
            s for s in original.plan.segments if s.id != target["segment_id"]]
        assert [t for t in result["trains"] if t["segment_id"] != target["segment_id"]] == [
            t for t in fleet if t["segment_id"] != target["segment_id"]]
        assert result["summary"]["source_run_id"] == source_id
        assert result["verdict"] == d["kpis"]["verdict"]
        assert len(result["safety_events"]) == d["kpis"]["headway_safety_violations"]
        for key in ("n_cargos", "loco_type", "simulate_yard"):
            assert result["summary"][key] == source["summary"][key]
        assert result["mitigated"] == source["mitigated"]
        assert result["corridors"] == source["corridors"]
        def manifest(rows):
            return [(t["train_id"], t["segment_id"], t["load_tons"], t["loco"]) for t in rows]
        assert manifest(result["trains"]) == manifest(fleet)
        moved = next(t for t in result["trains"] if t["train_id"] == tid)
        assert abs(moved["arrive_hrs"] - d["kpis"]["new_eta"]) < 0.006
        if not i:
            assert abs(moved["ready_hrs"] - target["ready_hrs"] - 2) < 0.002
        else:
            assert result["verdict"] == "REJECT" and result["safety_events"]
            assert all(tid in e["trains"] for e in result["safety_events"])
            assert result["summary"]["stressed_segments"] == [target["segment_id"]]
            departures = sorted(t["depart_hrs"] for t in result["trains"] if t["segment_id"] == target["segment_id"])
            assert abs((departures[1] - departures[0]) * 3600 - 10) < 3.61
        decisions.append(record)
    assert len({source_id, *(d["evaluated_run_id"] for d in decisions)}) == 3
    replay_id = result["run_id"]
    with page.expect_response(BASE + RUNS + replay_id) as replay:
        button("Replay evaluated run " + replay_id).click()
    assert replay.value.request.method == "GET" and replay.value.json() == result
    expect(displayed).to_have_text(replay_id)
    expect(page.get_by_text("REJECT", exact=True).first).to_be_visible()
    expect(button("Confirm & Run Gate 2")).to_be_disabled()
    assert stored(source_id) == source and len(reruns) == 1
    page.get_by_role("button", name="Fleet & Alerts", exact=False).click()
    page.get_by_title("Pause", exact=True).click()
    page.get_by_text("DEPARTURE_CLEARANCE", exact=True).first.click()
    expect(page.locator("#sim-timeline-scrubber")).to_have_value(str(int(result["safety_events"][0]["t"])))
    capture("04-replay", displayed)
    (OUT / "replay.json.gz").write_bytes(gzip.compress(replay.value.body(), mtime=0))
    assert not errors, errors
    evidence = dict(browser=page.context.browser.version, source=source_id, network_source=source["network_source"],
                    source_summary=source["summary"], target=target, unconfirmed_http=422,
                    decisions=decisions, replay_get=RUNS + replay_id, replay_summary=result["summary"],
                    hazards=result["safety_events"], replay_sha256=sha256(replay.value.body()).hexdigest(),
                    exact_payload_equal=True, allocation_unchanged=True, unrelated_trains_unchanged=True, source_unchanged=True, dashboard_reruns=len(reruns))
    (OUT / "acceptance.json").write_text(json.dumps(evidence, indent=2), encoding="utf8")
    (OUT / "audit.jsonl").write_bytes(audit.read_bytes())
    print("PASS", replay_id, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        log = Path(tmp) / "audit.jsonl"
        with servers(log), sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True,
                                         args=["--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1600, "height": 1050})
            try:
                check(page, log)
            except Exception:
                print(page.locator("body").inner_text()[-1000:])
                raise
            finally:
                browser.close()
