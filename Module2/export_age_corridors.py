"""Export real gravity-ranked corridors from live PostgreSQL + Apache AGE (`freight_network`)."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Module1"))
sys.path.insert(0, str(ROOT / "Module2"))

from dotenv import load_dotenv
load_dotenv(ROOT / "Module1" / ".env")

import demand_pipeline_version3 as m2
import os
from db import get_db_connection


def _haversine_km(a: dict, b: dict) -> float:
    r = 6371.0
    dlat = math.radians(b["lat"] - a["lat"])
    dlon = math.radians(b["lon"] - a["lon"])
    x = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(a["lat"])) * math.cos(math.radians(b["lat"])) * math.sin(dlon / 2) ** 2
    )
    return r * 2 * math.atan2(math.sqrt(x), math.sqrt(1 - x))


def _fetch_named_stations_with_degrees() -> dict:
    """Fast SQL read over Apache AGE backing tables (avoids slow unindexed openCypher degree scan)."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT name, kind FROM ag_catalog.ag_label "
                "WHERE graph = (SELECT graphid FROM ag_catalog.ag_graph WHERE name = 'freight_network');"
            )
            labels = cur.fetchall()
            edge_tables = [name for name, kind in labels if kind == "e"]

            deg_sql = " UNION ALL ".join(
                f'SELECT start_id AS vid FROM freight_network."{et}" UNION ALL SELECT end_id AS vid FROM freight_network."{et}"'
                for et in edge_tables
            )
            cur.execute(
                f"""
                WITH deg AS (
                    SELECT vid, COUNT(*) AS degree FROM ({deg_sql}) t GROUP BY vid
                )
                SELECT ag_catalog.agtype_out(s.properties), COALESCE(d.degree, 1) AS degree
                FROM freight_network."Station" s
                LEFT JOIN deg d ON d.vid = s.id;
                """
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    hubs = {}
    for props_text, deg in rows:
        raw = props_text.split("::vertex")[0].strip()
        props = json.loads(raw)
        sid = props.get("id")
        sname = props.get("name")
        lat = props.get("latitude")
        lon = props.get("longitude")
        if not sid or not sname or str(sname).startswith("Node_") or lat is None or lon is None:
            continue
        hubs[str(sid)] = {"name": str(sname), "degree": int(deg), "lat": float(lat), "lon": float(lon)}
    return hubs


def export(n_corridors: int = 12, seed: int = 42, out_path: Path | None = None) -> list[dict]:
    hubs = _fetch_named_stations_with_degrees()
    print(f"Loaded {len(hubs)} named stations from freight_network.")

    ids = list(hubs)
    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            u, v = ids[i], ids[j]
            d = _haversine_km(hubs[u], hubs[v])
            if 10.0 <= d <= 120.0:
                score = math.sqrt(hubs[u]["degree"] * hubs[v]["degree"]) * math.log(1.0 + d)
                pairs.append(
                    (score, u, hubs[u]["name"], hubs[u]["degree"], v, hubs[v]["name"], hubs[v]["degree"], round(d, 2))
                )
    pairs.sort(reverse=True)

    rdf = m2.load_recent_dataset()
    latest = rdf[rdf["year"] == rdf["year"].max()]
    tot = latest["earnings_crore"].sum()
    shares = dict(zip(latest["commodity"], latest["earnings_crore"] / tot))
    comms = list(shares)
    wts = list(shares.values())
    rng = random.Random(seed)

    corridors = []
    for score, u, un, ud, v, vn, vd, d in pairs[:n_corridors]:
        comm = rng.choices(comms, weights=wts, k=1)[0]
        corridors.append(
            {
                "origin": u,
                "origin_name": un,
                "origin_deg": ud,
                "dest": v,
                "dest_name": vn,
                "dest_deg": vd,
                "distance_km": d,
                "gravity": round(score, 3),
                "commodity": comm,
                "weight": round(float(shares[comm] * 0.02), 6),
            }
        )

    target = out_path or (ROOT / "Module2" / "cold_start_revin_out" / "age_corridors.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(corridors, indent=2), encoding="utf-8")
    print(f"Saved {len(corridors)} real corridors to {target}:")
    for c in corridors:
        print(f"  {c['origin_name']} ({c['origin_deg']}) <-> {c['dest_name']} ({c['dest_deg']}) | {c['distance_km']} km | {c['commodity']} | w={c['weight']:.5f}")
    return corridors


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    export(n_corridors=n)
