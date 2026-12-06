"""Spatial geometry bridge for Module 4: maps 1D simulation chainage onto 2D freight_network polylines.

Resolution priority:
  1. Live Apache AGE `freight_network` graph (via Module1/db.py) when psycopg2 + PostgreSQL are available.
  2. Bundled Chennai OSM snapshot (`Module4/data/chennai_freight_network.json`).
  3. Deterministic Chennai-corridor fallback polyline for synthetic origin/destination IDs (e.g., tests).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
SNAPSHOT_PATH = DATA_DIR / "chennai_freight_network.json"
MODULE1_DIR = Path(__file__).resolve().parent.parent / "Module1"

# Built-in Chennai freight corridor landmarks used only if neither AGE nor snapshot file exists.
DEFAULT_STATIONS: Dict[str, dict] = {
    "CHENNAI_CENTRAL": {"id": "CHENNAI_CENTRAL", "name": "Chennai Central Yard", "lat": 13.0827, "lon": 80.2750, "kind": "yard"},
    "ENNORE_PORT": {"id": "ENNORE_PORT", "name": "Ennore Port Terminal", "lat": 13.2544, "lon": 80.3212, "kind": "yard"},
    "ATTIPATTU": {"id": "ATTIPATTU", "name": "Attipattu Siding", "lat": 13.2260, "lon": 80.2965, "kind": "siding"},
    "KORUKKUPET": {"id": "KORUKKUPET", "name": "Korukkupet Freight Yard", "lat": 13.1180, "lon": 80.2792, "kind": "yard"},
    "PATTARAVAKKAM": {"id": "PATTARAVAKKAM", "name": "Pattaravakkam", "lat": 13.1144, "lon": 80.1664, "kind": "station"},
    "TIRUVALLUR": {"id": "TIRUVALLUR", "name": "Tiruvallur", "lat": 13.1436, "lon": 79.9089, "kind": "station"},
    "ARAKKONAM": {"id": "ARAKKONAM", "name": "Arakkonam Junction", "lat": 13.0846, "lon": 79.6710, "kind": "yard"},
}


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return r * (2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a))))


def _cumulative_distances_m(coords: List[Tuple[float, float]]) -> List[float]:
    """Returns cumulative arc-length in meters along a list of (lon, lat) vertices."""
    if not coords:
        return [0.0]
    cum = [0.0]
    for i in range(1, len(coords)):
        lon0, lat0 = coords[i - 1]
        lon1, lat1 = coords[i]
        cum.append(cum[-1] + haversine_m(lat0, lon0, lat1, lon1))
    return cum


@dataclass
class TrackGeometry:
    """Resolved 2D polyline and siding anchor for one train corridor / segment."""
    segment_id: str
    origin: str
    destination: str
    path: List[Tuple[float, float]]      # [(lon, lat), ...]
    cum_dist_m: List[float]
    total_geo_m: float
    origin_coord: Tuple[float, float]    # (lon, lat)
    dest_coord: Tuple[float, float]      # (lon, lat)
    siding_id: str
    siding_name: str
    siding_coord: Tuple[float, float]    # (lon, lat)

    def interpolate(self, fraction: float) -> Tuple[float, float]:
        """Interpolates (lon, lat) along the track polyline for fraction in [0, 1]."""
        if len(self.path) == 1:
            return self.path[0]
        f = min(max(float(fraction), 0.0), 1.0)
        if f <= 0.0 or self.total_geo_m <= 1e-6:
            return self.path[0]
        if f >= 1.0:
            return self.path[-1]

        target_m = f * self.total_geo_m
        idx = int(np.searchsorted(self.cum_dist_m, target_m, side="right")) - 1
        idx = min(max(idx, 0), len(self.path) - 2)
        d0, d1 = self.cum_dist_m[idx], self.cum_dist_m[idx + 1]
        span = d1 - d0
        alpha = (target_m - d0) / span if span > 1e-6 else 0.0
        lon0, lat0 = self.path[idx]
        lon1, lat1 = self.path[idx + 1]
        return (
            round(lon0 + alpha * (lon1 - lon0), 6),
            round(lat0 + alpha * (lat1 - lat0), 6),
        )


def _offset_siding_coord(path: List[Tuple[float, float]], frac: float = 0.04) -> Tuple[float, float]:
    """Derives a clean visual siding position slightly off the main track near corridor entry."""
    if len(path) < 2:
        lon, lat = path[0]
        return (round(lon + 0.0018, 6), round(lat + 0.0015, 6))
    cum = _cumulative_distances_m(path)
    total = cum[-1] or 1.0
    target = frac * total
    idx = min(max(int(np.searchsorted(cum, target, side="right")) - 1, 0), len(path) - 2)
    lon0, lat0 = path[idx]
    lon1, lat1 = path[idx + 1]
    d0, d1 = cum[idx], cum[idx + 1]
    alpha = (target - d0) / (d1 - d0) if d1 > d0 else 0.0
    lon_b = lon0 + alpha * (lon1 - lon0)
    lat_b = lat0 + alpha * (lat1 - lat0)
    dx, dy = lon1 - lon0, lat1 - lat0
    norm = math.hypot(dx, dy) or 1.0
    # Perpendicular ~180 m lateral offset so siding circle is visually distinct from main track
    perp_lon, perp_lat = -dy / norm * 0.0018, dx / norm * 0.0018
    return (round(lon_b + perp_lon, 6), round(lat_b + perp_lat, 6))


def _synthetic_corridor(origin: str, destination: str, segment_id: str) -> TrackGeometry:
    """Deterministic Chennai-area polyline when origin/destination are synthetic labels."""
    anchors = list(DEFAULT_STATIONS.values())
    h_o = int(hashlib.sha256(origin.encode()).hexdigest()[:8], 16)
    h_d = int(hashlib.sha256(destination.encode()).hexdigest()[:8], 16)
    o_st = anchors[h_o % len(anchors)]
    d_st = anchors[h_d % len(anchors)]
    if o_st["id"] == d_st["id"]:
        d_st = anchors[(h_o + 3) % len(anchors)]

    p0 = (o_st["lon"], o_st["lat"])
    p3 = (d_st["lon"], d_st["lat"])
    # Smooth quadratic curve midpoint so multi-corridor synthetic tracks separate cleanly
    mx, my = 0.5 * (p0[0] + p3[0]), 0.5 * (p0[1] + p3[1])
    dx, dy = p3[0] - p0[0], p3[1] - p0[1]
    bend = 0.08 if (h_o % 2 == 0) else -0.08
    ctrl = (mx - dy * bend, my + dx * bend)

    path: List[Tuple[float, float]] = []
    steps = 20
    for k in range(steps + 1):
        u = k / steps
        lon = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * ctrl[0] + u ** 2 * p3[0]
        lat = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * ctrl[1] + u ** 2 * p3[1]
        path.append((round(lon, 6), round(lat, 6)))

    cum = _cumulative_distances_m(path)
    siding_coord = _offset_siding_coord(path)
    return TrackGeometry(
        segment_id=segment_id,
        origin=origin,
        destination=destination,
        path=path,
        cum_dist_m=cum,
        total_geo_m=cum[-1],
        origin_coord=path[0],
        dest_coord=path[-1],
        siding_id=f"SIDING_{segment_id}",
        siding_name=f"{o_st['name']} Entry Siding",
        siding_coord=siding_coord,
    )


class FreightNetworkGeo:
    """Loaded geospatial representation of `freight_network` with corridor resolution."""

    def __init__(
        self,
        source: str,
        stations: List[dict],
        sidings: List[dict],
        track_lines: List[dict],
        corridors: Dict[str, dict],
        graph: Optional[nx.Graph] = None,
    ):
        self.source = source
        self.stations = stations
        self.sidings = sidings
        self.track_lines = track_lines
        self.corridors = corridors
        self.graph = graph or nx.Graph()
        self.station_by_id: Dict[str, dict] = {s["id"]: s for s in stations}
        self.siding_by_id: Dict[str, dict] = {s["id"]: s for s in sidings}
        self._resolved_cache: Dict[Tuple[str, str, str], TrackGeometry] = {}

    @classmethod
    def from_age(cls) -> Optional["FreightNetworkGeo"]:
        """Attempts to load `freight_network` from live PostgreSQL + Apache AGE."""
        if str(MODULE1_DIR) not in sys.path:
            sys.path.insert(0, str(MODULE1_DIR))
        try:
            import psycopg2  # noqa: F401
            import db as m1_db
        except Exception:
            return None

        try:
            # Fast probe with 1.5s connect timeout so offline runs don't stall
            conn = psycopg2.connect(
                host=m1_db.DB_HOST,
                port=m1_db.DB_PORT,
                dbname=m1_db.DB_NAME,
                user=m1_db.DB_USER,
                password=m1_db.DB_PASS,
                connect_timeout=1,
            )
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("LOAD 'age';")
                cur.execute('SET search_path = ag_catalog, "$user", public;')
                cur.execute(
                    f"SELECT * FROM cypher('{m1_db.GRAPH_NAME}', $$"
                    "MATCH (n) WHERE n.latitude IS NOT NULL AND n.longitude IS NOT NULL "
                    "RETURN n.id, labels(n), n.name, n.latitude, n.longitude"
                    "$$) AS (id agtype, labels agtype, name agtype, lat agtype, lon agtype);"
                )
                node_rows = cur.fetchall()
                cur.execute(
                    f"SELECT * FROM cypher('{m1_db.GRAPH_NAME}', $$"
                    "MATCH (a)-[r]->(b) WHERE type(r) = 'TrackSegment' OR type(r) = 'STATION_LINK' "
                    "RETURN a.id, b.id, r.length_km, r.distance_km, type(r)"
                    "$$) AS (src agtype, tgt agtype, len1 agtype, len2 agtype, etype agtype);"
                )
                edge_rows = cur.fetchall()
            conn.close()
        except Exception:
            return None

        if not node_rows:
            return None

        g = nx.Graph()
        stations: List[dict] = []
        sidings: List[dict] = []
        for nid_raw, lbl_raw, name_raw, lat_raw, lon_raw in node_rows:
            nid = str(nid_raw).strip('"')
            lbls = str(lbl_raw)
            name = str(name_raw).strip('"') if name_raw and str(name_raw) != "null" else nid
            lat, lon = float(lat_raw), float(lon_raw)
            kind = "siding" if "Siding" in lbls else "yard" if "Terminal" in lbls else "station"
            g.add_node(nid, lat=lat, lon=lon, name=name, kind=kind)
            if not name.startswith("Node_"):
                entry = {"id": nid, "name": name, "lat": round(lat, 6), "lon": round(lon, 6), "kind": kind}
                if kind == "siding":
                    sidings.append(entry)
                else:
                    stations.append(entry)

        track_lines: List[dict] = []
        for idx, (src_r, tgt_r, l1_r, l2_r, et_r) in enumerate(edge_rows):
            src = str(src_r).strip('"')
            tgt = str(tgt_r).strip('"')
            if src not in g or tgt not in g:
                continue
            d1 = float(l1_r) if l1_r and str(l1_r) != "null" else 0.0
            d2 = float(l2_r) if l2_r and str(l2_r) != "null" else 0.0
            w = d1 if d1 > 0 else d2 if d2 > 0 else 0.1
            et = str(et_r).strip('"')
            g.add_edge(src, tgt, weight=w, rail_type=et)
            if et == "TrackSegment":
                sn, tn = g.nodes[src], g.nodes[tgt]
                track_lines.append({
                    "way_id": idx,
                    "railway": "rail",
                    "coords": [[round(sn["lon"], 6), round(sn["lat"], 6)], [round(tn["lon"], 6), round(tn["lat"], 6)]],
                })

        return cls(
            source="apache_age",
            stations=stations,
            sidings=sidings[:120],
            track_lines=track_lines,
            corridors={},
            graph=g,
        )

    @classmethod
    def from_snapshot(cls, path: Path = SNAPSHOT_PATH) -> Optional["FreightNetworkGeo"]:
        """Loads bundled Chennai OSM rail snapshot from disk."""
        if not path.exists():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        g = nx.Graph()
        for st in raw.get("stations", []):
            g.add_node(st["id"], lat=st["lat"], lon=st["lon"], name=st["name"], kind=st.get("kind", "station"))
        for sd in raw.get("sidings", []):
            g.add_node(sd["id"], lat=sd["lat"], lon=sd["lon"], name=sd["name"], kind="siding")
        for line in raw.get("track_lines", []):
            coords = line.get("coords", [])
            for i in range(len(coords) - 1):
                lon0, lat0 = coords[i]
                lon1, lat1 = coords[i + 1]
                n0 = f"GEO_{lon0:.6f}_{lat0:.6f}"
                n1 = f"GEO_{lon1:.6f}_{lat1:.6f}"
                g.add_node(n0, lat=lat0, lon=lon0, kind="track")
                g.add_node(n1, lat=lat1, lon=lon1, kind="track")
                g.add_edge(n0, n1, weight=haversine_m(lat0, lon0, lat1, lon1) / 1000.0)
        sidings = raw.get("sidings", [])
        if not sidings:
            seen_siding_cells = set()
            for line in raw.get("track_lines", []):
                if line.get("railway") in ("siding", "spur") and line.get("coords"):
                    coords = line["coords"]
                    mid = coords[len(coords) // 2]
                    cell = (round(mid[0], 3), round(mid[1], 3))
                    if cell in seen_siding_cells:
                        continue
                    seen_siding_cells.add(cell)
                    sidings.append({
                        "id": f"OSM_SIDING_{line['way_id']}",
                        "name": f"Track Siding #{line['way_id']}",
                        "lon": round(float(mid[0]), 6),
                        "lat": round(float(mid[1]), 6),
                        "kind": "siding",
                    })
                    if len(sidings) >= 120:
                        break
        return cls(
            source=raw.get("source", "osm_chennai_snapshot"),
            stations=raw.get("stations", []),
            sidings=sidings,
            track_lines=raw.get("track_lines", []),
            corridors=raw.get("corridors", {}),
            graph=g,
        )

    @classmethod
    def load(cls) -> "FreightNetworkGeo":
        """Loads from Apache AGE if reachable, else bundled Chennai OSM snapshot, else built-in fallback."""
        age = cls.from_age()
        if age is not None:
            return age
        snap = cls.from_snapshot()
        if snap is not None:
            return snap
        stations = list(DEFAULT_STATIONS.values())
        sidings = [s for s in stations if s["kind"] == "siding"]
        return cls(source="synthetic_fallback", stations=stations, sidings=sidings, track_lines=[], corridors={})

    def _nearest_siding(self, lon: float, lat: float, fallback_path: List[Tuple[float, float]], segment_id: str) -> Tuple[str, str, Tuple[float, float]]:
        """Finds a nearby siding from the network within ~1.5 km of the corridor entry, or synthesizes one."""
        best = None
        best_m = 1_500.0
        for sd in self.sidings:
            d = haversine_m(lat, lon, sd["lat"], sd["lon"])
            if d < best_m:
                best_m = d
                best = sd
        if best is not None:
            return best["id"], best["name"], (best["lon"], best["lat"])
        coord = _offset_siding_coord(fallback_path)
        return f"SIDING_{segment_id}", f"{segment_id} Entry Siding", coord

    def resolve_corridor(self, origin: str, destination: str, segment_id: str) -> TrackGeometry:
        """Maps a logical (origin, destination, segment_id) corridor onto a [lon, lat] polyline."""
        key = (origin, destination, segment_id)
        if key in self._resolved_cache:
            return self._resolved_cache[key]

        path: Optional[List[Tuple[float, float]]] = None

        # 1. Exact or reversed precomputed corridor from snapshot
        fwd = f"{origin}->{destination}"
        rev = f"{destination}->{origin}"
        if fwd in self.corridors:
            path = [(float(p[0]), float(p[1])) for p in self.corridors[fwd]["path"]]
        elif rev in self.corridors:
            path = [(float(p[0]), float(p[1])) for p in reversed(self.corridors[rev]["path"])]

        # 2. Shortest path in live graph
        if path is None and origin in self.graph and destination in self.graph:
            if nx.has_path(self.graph, origin, destination):
                nodes = nx.shortest_path(self.graph, origin, destination, weight="weight")
                path = [
                    (round(float(self.graph.nodes[n]["lon"]), 6), round(float(self.graph.nodes[n]["lat"]), 6))
                    for n in nodes
                ]

        # 3. Direct curve between known station endpoints if graph path is disconnected
        if path is None and origin in self.station_by_id and destination in self.station_by_id:
            s_o, s_d = self.station_by_id[origin], self.station_by_id[destination]
            p0 = (s_o["lon"], s_o["lat"])
            p1 = (s_d["lon"], s_d["lat"])
            path = [
                (round(p0[0] + (p1[0] - p0[0]) * (k / 16), 6), round(p0[1] + (p1[1] - p0[1]) * (k / 16), 6))
                for k in range(17)
            ]

        if path is None or len(path) < 2:
            geom = _synthetic_corridor(origin, destination, segment_id)
            self._resolved_cache[key] = geom
            return geom

        cum = _cumulative_distances_m(path)
        sid_id, sid_name, sid_coord = self._nearest_siding(path[0][0], path[0][1], path, segment_id)
        geom = TrackGeometry(
            segment_id=segment_id,
            origin=origin,
            destination=destination,
            path=path,
            cum_dist_m=cum,
            total_geo_m=cum[-1],
            origin_coord=path[0],
            dest_coord=path[-1],
            siding_id=sid_id,
            siding_name=sid_name,
            siding_coord=sid_coord,
        )
        self._resolved_cache[key] = geom
        return geom


@lru_cache(maxsize=1)
def get_network_geo() -> FreightNetworkGeo:
    """Cached singleton loader for `freight_network` geometry."""
    return FreightNetworkGeo.load()
