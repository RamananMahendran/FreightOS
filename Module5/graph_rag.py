"""FreightOS Module 5 Graph-RAG Engine.

Queries Apache AGE (`freight_network`) when reachable and fuses topology,
Module 2 demand forecasts, and Module 4 live fleet telemetry into grounded context
with hybrid embedding (`nomic-embed-text:latest`) + lexical retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import httpx
import networkx as nx
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
MODULE1_DIR = ROOT_DIR / "Module1"
MODULE4_DIR = ROOT_DIR / "Module4"

for _p in (str(ROOT_DIR), str(MODULE1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Module2 import forecast_store
from Module4.params import LOCOS, RAKE_RESPONSE_S
from Module4.geo import FreightNetworkGeo, get_network_geo
from .llm_client import OllamaClient
from .schemas import RetrievedFact

MODULE4_URL = os.getenv("MODULE4_BASE_URL", "http://127.0.0.1:8004")

_MUTATING_CYPHER_RE = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|INSERT|UPDATE)\b",
    re.IGNORECASE,
)


def is_readonly_cypher(cypher: str) -> bool:
    """Strictly rejects any mutating Cypher/SQL keywords."""
    return bool(cypher.strip()) and not _MUTATING_CYPHER_RE.search(cypher)


def _cosine_sim(a: List[float], b: List[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


@dataclass
class OperationalContext:
    """Grounded snapshot of freight_network, cargo demand, and active Module 4 fleet."""
    network_source: str
    geo: FreightNetworkGeo
    trains: Dict[str, dict]
    corridors: Dict[str, dict]
    stations_by_id: Dict[str, dict]
    stations_by_name: Dict[str, dict]
    commodities: Dict[str, dict]
    safety_events: List[dict]
    verdict: str
    facts: List[RetrievedFact] = field(default_factory=list)


class GraphRAGEngine:
    """Knowledge Graph + Hybrid RAG retriever grounded in FreightOS data."""

    def __init__(self, llm: Optional[OllamaClient] = None):
        self.llm = llm or OllamaClient()
        self._embed_cache: Dict[str, List[float]] = {}
        self._ctx_cache: Dict[int, OperationalContext] = {}

    def _try_age_cypher(self, cypher: str) -> Optional[List[Any]]:
        """Executes a read-only openCypher query against Apache AGE if reachable."""
        if not is_readonly_cypher(cypher):
            raise ValueError("Mutating Cypher queries are forbidden in Graph-RAG.")
        try:
            import psycopg2
            import db as m1_db
        except Exception:
            return None

        try:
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
                sql = f"SELECT * FROM cypher('{m1_db.GRAPH_NAME}', $${cypher}$$) AS (res agtype);"
                cur.execute(sql)
                rows = cur.fetchall()
            conn.close()
            return rows
        except Exception:
            return None

    def _fetch_sim_snapshot(self, n_cargos: int = 30) -> dict:
        """Fetches active fleet & corridors from Module 4 HTTP service, or in-process fallback."""
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.post(
                    f"{MODULE4_URL}/api/v1/sim/run",
                    json={"n_cargos": n_cargos, "loco_type": "WAG_9", "mitigated": True},
                )
                if r.status_code == 200:
                    return r.json()
        except Exception:
            pass

        # In-process fallback (works during offline pytest or standalone Module 5 startup)
        from Module4.api import SimControlRequest, run_control_request
        _, payload = run_control_request(SimControlRequest(n_cargos=n_cargos))
        return payload

    def load_context(self, n_cargos: int = 30, refresh: bool = False) -> OperationalContext:
        if not refresh and n_cargos in self._ctx_cache:
            return self._ctx_cache[n_cargos]

        ctx = self.context_from_snapshot(self._fetch_sim_snapshot(n_cargos=n_cargos))
        self._ctx_cache[n_cargos] = ctx
        return ctx

    def context_from_snapshot(self, sim: dict) -> OperationalContext:
        geo = get_network_geo()

        trains = {t["train_id"]: t for t in sim.get("trains", [])}
        corridors = {c["segment_id"]: c for c in sim.get("corridors", [])}
        stations_by_id = {s["id"]: s for s in sim.get("stations", geo.stations)}
        stations_by_name = {s["name"].lower(): s for s in stations_by_id.values() if s.get("name")}

        # Aggregate Module 2 commodity & OD priors
        commodities: Dict[str, dict] = {}
        raw_cargos = sim.get("cargos")
        if raw_cargos is None:
            path = forecast_store.FORECAST_FILE
            raw_cargos = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        for c in raw_cargos:
            comm = c.get("commodity", "Unknown")
            entry = commodities.setdefault(
                comm, {"commodity": comm, "shipments": 0, "total_tons": 0.0, "corridors": set()}
            )
            entry["shipments"] += 1
            entry["total_tons"] += float(c.get("weight", 0.0))
            entry["corridors"].add(f"{c.get('origin')} -> {c.get('destination')}")
        for entry in commodities.values():
            entry["corridors"] = sorted(entry["corridors"])
            entry["total_tons"] = round(entry["total_tons"], 1)

        facts = self._build_facts(geo, trains, corridors, stations_by_id, commodities, sim)
        ctx = OperationalContext(
            network_source=sim.get("network_source", geo.source),
            geo=geo,
            trains=trains,
            corridors=corridors,
            stations_by_id=stations_by_id,
            stations_by_name=stations_by_name,
            commodities=commodities,
            safety_events=sim.get("safety_events", []),
            verdict=sim.get("verdict", "ACCEPT"),
            facts=facts,
        )
        return ctx

    def _build_facts(
        self,
        geo: FreightNetworkGeo,
        trains: Dict[str, dict],
        corridors: Dict[str, dict],
        stations_by_id: Dict[str, dict],
        commodities: Dict[str, dict],
        sim: dict,
    ) -> List[RetrievedFact]:
        facts: List[RetrievedFact] = []

        # 1. Active Trains
        for tid, t in trains.items():
            facts.append(
                RetrievedFact(
                    source="module4_fleet",
                    kind="train",
                    score=0.0,
                    title=f"Train {tid} ({t['segment_id']})",
                    content=(
                        f"Train {tid} runs on {t['segment_id']} from {t['origin_name']} ({t['origin']}) "
                        f"to {t['destination_name']} ({t['destination']}) using {t['loco']}. "
                        f"Ready T+{t['ready_hrs']:.2f}h, Depart T+{t['depart_hrs']:.2f}h, "
                        f"Arrive T+{t['arrive_hrs']:.2f}h, Peak Speed {t['peak_speed_kmh']} km/h, "
                        f"Load {t['load_tons']} tons ({t['utilization']*100:.1f}% utilization)."
                    ),
                    metadata=t,
                )
            )

        # 2. Active Corridors
        for sid, c in corridors.items():
            o_name = stations_by_id.get(c["origin"], {}).get("name", c["origin"])
            d_name = stations_by_id.get(c["destination"], {}).get("name", c["destination"])
            facts.append(
                RetrievedFact(
                    source="freight_network",
                    kind="corridor",
                    score=0.0,
                    title=f"Corridor {sid}: {o_name} -> {d_name}",
                    content=(
                        f"Corridor {sid} connects {o_name} ({c['origin']}) to {d_name} ({c['destination']}). "
                        f"Sim track length {c['length_km']} km, OSM geo distance {c['geo_length_km']} km."
                    ),
                    metadata={"segment_id": sid, "origin": c["origin"], "destination": c["destination"]},
                )
            )

        # 3. Active & Named Stations
        active_stations = [s for s in stations_by_id.values() if s.get("active")]
        for st in active_stations:
            facts.append(
                RetrievedFact(
                    source="freight_network",
                    kind="station",
                    score=0.0,
                    title=f"Active Hub: {st['name']} ({st['id']})",
                    content=(
                        f"Station/Yard {st['name']} ({st['id']}, kind={st.get('kind', 'station')}) "
                        f"at coordinates ({st['lat']}, {st['lon']}) is an active freight origin/destination."
                    ),
                    metadata=st,
                )
            )

        # 4. Commodity Demand Priors (Module 2)
        for comm, info in commodities.items():
            o_d_labels = []
            for pair in info["corridors"][:5]:
                parts = pair.split(" -> ")
                o_lbl = stations_by_id.get(parts[0], {}).get("name", parts[0])
                d_lbl = stations_by_id.get(parts[1], {}).get("name", parts[1])
                o_d_labels.append(f"{o_lbl} ({parts[0]}) -> {d_lbl} ({parts[1]})")
            facts.append(
                RetrievedFact(
                    source="module2_demand",
                    kind="commodity",
                    score=0.0,
                    title=f"Commodity Demand: {comm}",
                    content=(
                        f"Forecasted {comm} freight: {info['shipments']} scheduled cargo orders totaling "
                        f"{info['total_tons']} metric tons across corridors: {'; '.join(o_d_labels)}."
                    ),
                    metadata={"commodity": comm, "shipments": info["shipments"], "total_tons": info["total_tons"]},
                )
            )

        # 5. Physics, Locomotive Tariffs & Safety Rules
        facts.extend([
            RetrievedFact(
                source="spec_powertrain",
                kind="specification",
                score=0.0,
                title="Locomotive Traction & Energy Tariffs",
                content=(
                    f"FreightOS rolling stock models: WAG-9 (electric heavy freight, {LOCOS['WAG_9'].traction_summary}, "
                    f"0.12 INR/ton-km), WAG-12B (22.5 t axle load, {LOCOS['WAG_12B'].traction_summary}, "
                    f"0.09 INR/ton-km), WDG-4D (diesel freight, {LOCOS['WDG_4D'].traction_summary}, 0.18 INR/ton-km). "
                    "Base dispatch fee 5000 INR, crew overhead 1500 INR/hr, intermediate dwell 3 min/hop."
                ),
            ),
            RetrievedFact(
                source="spec_safety",
                kind="safety_rule",
                score=0.0,
                title="Moving-Block & V2V Headway Safety Rules",
                content=(
                    "Static block headway is 15 minutes (0.25 hrs). V2V Virtual Coupling compresses headway "
                    "to 3 minutes (0.05 hrs) for convoys departing within 30 minutes. Conservative braking "
                    f"models follower service braking after 1.0s V2V latency + {RAKE_RESPONSE_S:.2f}s estimated brake response behind "
                    "a leader emergency deceleration plus 50 m standstill margin."
                ),
            ),
            RetrievedFact(
                source="module4_triage",
                kind="telemetry_summary",
                score=0.0,
                title=f"Current Simulation Verdict: {sim.get('verdict', 'ACCEPT')}",
                content=(
                    f"Latest simulation on {sim.get('network_source', geo.source)} has verdict {sim.get('verdict', 'ACCEPT')}, "
                    f"{len(trains)} trains, {len(corridors)} corridors, and {len(sim.get('safety_events', []))} safety violations."
                ),
            ),
        ])
        return facts

    def _run_graph_query(self, query: str, ctx: OperationalContext) -> Tuple[Optional[str], List[RetrievedFact]]:
        """Generates a read-only openCypher graph query for topology questions and returns graph facts."""
        q = query.lower()
        cypher: Optional[str] = None
        extra_facts: List[RetrievedFact] = []

        # Check if user asks about shortest path or stations or sidings
        mentioned_stations = [
            st for name_l, st in ctx.stations_by_name.items()
            if len(name_l) >= 4 and name_l in q
        ]
        # Also check explicit OSM_NODE_ IDs
        for m in re.findall(r"OSM_NODE_\d+", query.upper()):
            if m in ctx.stations_by_id:
                mentioned_stations.append(ctx.stations_by_id[m])

        if len(mentioned_stations) >= 2:
            s1, s2 = mentioned_stations[0], mentioned_stations[1]
            cypher = (
                f"MATCH p = shortestPath((a:Station {{id: '{s1['id']}'}})-[:TrackSegment|STATION_LINK*..120]-(b:Station {{id: '{s2['id']}'}})) "
                "RETURN a.name, b.name, length(p)"
            )
            age_rows = self._try_age_cypher(cypher)
            if age_rows:
                extra_facts.append(
                    RetrievedFact(
                        source="apache_age:freight_network",
                        kind="graph_path",
                        score=2.5,
                        title=f"AGE Shortest Path: {s1['name']} -> {s2['name']}",
                        content=f"Apache AGE query returned: {age_rows[0]}",
                    )
                )
            elif s1["id"] in ctx.geo.graph and s2["id"] in ctx.geo.graph and nx.has_path(ctx.geo.graph, s1["id"], s2["id"]):
                dist_km = nx.shortest_path_length(ctx.geo.graph, s1["id"], s2["id"], weight="weight")
                hops = len(nx.shortest_path(ctx.geo.graph, s1["id"], s2["id"], weight="weight")) - 1
                extra_facts.append(
                    RetrievedFact(
                        source=f"graph:{ctx.network_source}",
                        kind="graph_path",
                        score=2.5,
                        title=f"Rail Graph Route: {s1['name']} -> {s2['name']}",
                        content=(
                            f"Shortest rail path from {s1['name']} ({s1['id']}) to {s2['name']} ({s2['id']}) "
                            f"spans {dist_km:.2f} km across {hops} track graph segments."
                        ),
                    )
                )
        elif any(w in q for w in ("station", "siding", "yard", "network", "node", "corridor", "route")):
            cypher = "MATCH (s:Station) WHERE s.name IS NOT NULL RETURN s.id, s.name, s.latitude, s.longitude LIMIT 25"
            self._try_age_cypher(cypher)  # opportunistically hit AGE if active

        return cypher, extra_facts

    def retrieve(self, query: str, ctx: OperationalContext, top_k: int = 6, use_embeddings: bool = True) -> Tuple[Optional[str], List[RetrievedFact]]:
        """Hybrid retrieval: Cypher graph traversal + lexical entity boost + Ollama embeddings."""
        cypher, graph_facts = self._run_graph_query(query, ctx)
        candidates = list(graph_facts) + [f.model_copy() for f in ctx.facts]

        q_lower = query.lower()
        q_tokens = set(re.findall(r"[a-z0-9_]+", q_lower))

        # Optional semantic similarity using Ollama nomic-embed-text
        q_vec: Optional[List[float]] = None
        doc_vecs: List[Optional[List[float]]] = [None] * len(candidates)
        if use_embeddings:
            texts_to_embed = [query]
            missing_idx = []
            for idx, fact in enumerate(candidates):
                cache_key = f"{fact.title}::{fact.content}"
                if cache_key in self._embed_cache:
                    doc_vecs[idx] = self._embed_cache[cache_key]
                else:
                    missing_idx.append((idx, cache_key))
                    texts_to_embed.append(cache_key)
            embs = self.llm.embed_sync(texts_to_embed)
            if embs and len(embs) == len(texts_to_embed):
                q_vec = embs[0]
                for offset, (idx, cache_key) in enumerate(missing_idx, start=1):
                    self._embed_cache[cache_key] = embs[offset]
                    doc_vecs[idx] = embs[offset]

        for idx, fact in enumerate(candidates):
            text_l = f"{fact.title} {fact.content}".lower()
            doc_tokens = set(re.findall(r"[a-z0-9_]+", text_l))
            overlap = len(q_tokens & doc_tokens)
            lex_score = overlap / max(math.sqrt(len(q_tokens) + 1), 1.0)

            # Strong exact entity boost for train IDs, corridor IDs, commodities, and stations
            entity_boost = 0.0
            for tid in ctx.trains:
                if tid.lower() in q_lower and tid.lower() in text_l:
                    entity_boost += 2.5
            for cid in ctx.corridors:
                if cid.lower() in q_lower and cid.lower() in text_l:
                    entity_boost += 2.0
            for comm in ctx.commodities:
                if comm.lower() in q_lower and comm.lower() in text_l:
                    entity_boost += 2.0
            if fact.source.startswith("apache_age") or fact.source.startswith("graph:"):
                entity_boost += 2.0

            sem_score = _cosine_sim(q_vec, doc_vecs[idx]) if (q_vec and doc_vecs[idx]) else 0.0
            fact.score = round(lex_score + entity_boost + 1.5 * sem_score, 4)

        candidates.sort(key=lambda f: f.score, reverse=True)
        return cypher, candidates[:top_k]

    async def answer_query(
        self,
        query: str,
        n_cargos: int = 30,
        use_llm: bool = True,
        ctx: Optional[OperationalContext] = None,
    ) -> Tuple[str, str, Optional[str], List[RetrievedFact], OperationalContext]:
        """Answers a natural-language question strictly grounded in retrieved Graph-RAG facts."""
        ctx = ctx or self.load_context(n_cargos=n_cargos)
        cypher, retrieved = self.retrieve(query, ctx, top_k=6, use_embeddings=use_llm)

        if use_llm:
            context_block = "\n".join(
                f"[{i + 1}] ({f.source}) {f.title}: {f.content}"
                for i, f in enumerate(retrieved)
            )
            system_prompt = (
                "You are the FreightOS Operational Rail Copilot. "
                "Answer the operator's question concisely in 2-5 bullet points or sentences using ONLY "
                "the retrieved ground-truth FreightOS context below. Never invent train IDs, station names, "
                "tonnages, or times that are not explicitly in the context."
            )
            prompt = f"Context:\n{context_block}\n\nOperator Question: {query}\n\nGrounded Answer:"
            llm_ans = await self.llm.generate(prompt=prompt, system=system_prompt)
            if llm_ans:
                return llm_ans, f"ollama:{self.llm.model}", cypher, retrieved, ctx

        # Deterministic grounded synthesis fallback (zero hallucination)
        lines = [f"Grounded operational context ({ctx.network_source}, verdict={ctx.verdict}):"]
        for f in retrieved[:4]:
            lines.append(f"• {f.title}: {f.content}")
        return "\n".join(lines), "grounded_fallback", cypher, retrieved, ctx
