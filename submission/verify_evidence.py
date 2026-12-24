"""Verify the recorded decisions and the exact replay offline with Python 3."""
import gzip
import hashlib
import json
from pathlib import Path
import sys


def verify(folder):
    report = json.loads((folder / "acceptance.json").read_text(encoding="utf8"))
    log = [json.loads(line) for line in (folder / "audit.jsonl").read_text(encoding="utf8").splitlines()]
    body = gzip.decompress((folder / "replay.json.gz").read_bytes())
    assert hashlib.sha256(body).hexdigest() == report["replay_sha256"]
    viewer = folder.parent / "Replay.html"
    if folder.name == "evidence" and viewer.exists():
        embedded = viewer.read_bytes().split(b'<script id="payload" type="application/json">', 1)[1]
        assert embedded.split(b"</script>", 1)[0] == body
    replay = json.loads(body)
    assert log == report["decisions"]
    approved, rejected = log
    assert report["unconfirmed_http"] == 422
    assert approved["gate1_confirmed"] and approved["gate2_passed"]
    assert approved["status"] == "APPROVED_FOR_DISPATCH"
    assert rejected["gate1_confirmed"] and not rejected["gate2_passed"]
    assert rejected["status"] == "REJECTED_BY_SIMULATOR"
    assert approved["audit_id"] != rejected["audit_id"]
    assert approved["run_id"] == rejected["run_id"] == report["source"] == replay["summary"]["source_run_id"]
    assert len({report["source"], approved["evaluated_run_id"], rejected["evaluated_run_id"]}) == 3
    assert approved["target_train_id"] == rejected["target_train_id"] == report["target"]["train_id"]
    assert replay["run_id"] == rejected["evaluated_run_id"]
    assert report["replay_get"] == "/api/v1/sim/runs/" + replay["run_id"]
    assert replay["summary"] == report["replay_summary"]
    assert replay["verdict"] == rejected["kpis"]["verdict"] == "REJECT"
    assert replay["safety_events"] == report["hazards"]
    assert len(report["hazards"]) == rejected["kpis"]["headway_safety_violations"] > 0
    assert all(e["segment_id"] == rejected["proposed_route_id"] for e in report["hazards"])
    assert replay["frames"] and report["dashboard_reruns"] == 1
    print("Verified", report["source"], "->", replay["run_id"], len(replay["frames"]), "frames")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "evidence")
