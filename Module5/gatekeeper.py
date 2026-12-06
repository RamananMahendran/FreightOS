"""Module 5 Systemic Triage Gatekeeper (Two-Gate Hallucination Filter + Audit Trail)."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Deque, List, Optional
import uuid

from fastapi import HTTPException
import httpx

from .graph_rag import GraphRAGEngine, OperationalContext
from .schemas import AuditEntry, CopilotCommandPayload, TriageValidationResponse

MODULE4_BASE_URL = os.getenv("MODULE4_BASE_URL", "http://127.0.0.1:8004").rstrip("/")
SIMULATOR_ENGINE_URL = os.getenv("SIMULATOR_ENGINE_URL", f"{MODULE4_BASE_URL}/execute-co-sim")
AUDIT_LOG_PATH = Path(__file__).resolve().parent / "audit_log.jsonl"


class GatekeeperService:
    """Enforces Gate 1 (explicit intent confirmation), Entity Grounding, and Gate 2 (Module 4 physics)."""

    def __init__(
        self,
        rag: Optional[GraphRAGEngine] = None,
        simulator_url: str = SIMULATOR_ENGINE_URL,
        module4_base_url: str = MODULE4_BASE_URL,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.rag = rag or GraphRAGEngine()
        self.simulator_url = simulator_url
        self.module4_base_url = module4_base_url.rstrip("/")
        self.http_transport = http_transport
        self._audit: Deque[AuditEntry] = deque(maxlen=100)

    def get_audit_log(self) -> List[AuditEntry]:
        return list(reversed(self._audit))

    def _record_audit(
        self,
        payload: CopilotCommandPayload,
        status: str,
        reason: str,
        gate1: bool,
        gate2: bool,
        kpis: dict,
    ) -> AuditEntry:
        entry = AuditEntry(
            audit_id=f"AUD-{uuid.uuid4().hex[:8].upper()}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            operator_id=payload.operator_id,
            command_intent=payload.command_intent,
            target_train_id=payload.target_train_id,
            proposed_route_id=payload.proposed_route_id,
            action_type=payload.action_type,
            gate1_confirmed=gate1,
            gate2_passed=gate2,
            status=status,
            reason=reason,
            kpis=kpis,
        )
        self._audit.append(entry)
        try:
            with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(entry.model_dump_json() + "\n")
        except OSError:
            pass
        return entry

    async def validate(self, payload: CopilotCommandPayload) -> TriageValidationResponse:
        # Gate 1: Explicit human confirmation of extracted intent (Spec Section 6.7)
        if not payload.operator_confirmed_intent:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Operator has not confirmed the extracted command intent "
                    f"(train={payload.target_train_id}, route={payload.proposed_route_id}). "
                    "Confirm intent before requesting simulation validation."
                ),
            )

        # Ground-truth entity check against active fleet & freight_network (anti-hallucination filter)
        ctx: OperationalContext = self.rag.load_context()
        if payload.target_train_id not in ctx.trains:
            reason = (
                f"Hallucination blocked: target train '{payload.target_train_id}' does not exist in active fleet "
                f"({', '.join(sorted(ctx.trains.keys()))})."
            )
            entry = self._record_audit(
                payload,
                status="REJECTED_HALLUCINATION",
                reason=reason,
                gate1=True,
                gate2=False,
                kpis={"headway_safety_violations": 0},
            )
            return TriageValidationResponse(
                status="REJECTED_HALLUCINATION",
                reason=reason,
                gate1_confirmed=True,
                gate2_passed=False,
                kpis={"known_trains": sorted(ctx.trains.keys())},
                audit_id=entry.audit_id,
                timestamp=entry.timestamp,
            )

        route_valid = (
            payload.proposed_route_id in ctx.corridors
            or payload.proposed_route_id.startswith(("BYPASS", "CORRIDOR_BYPASS", "ROUTE_BYPASS"))
            or payload.proposed_route_id in ctx.stations_by_id
        )
        if not route_valid:
            reason = (
                f"Hallucination blocked: route '{payload.proposed_route_id}' is not a valid corridor or bypass override."
            )
            entry = self._record_audit(
                payload,
                status="REJECTED_HALLUCINATION",
                reason=reason,
                gate1=True,
                gate2=False,
                kpis={"headway_safety_violations": 0},
            )
            return TriageValidationResponse(
                status="REJECTED_HALLUCINATION",
                reason=reason,
                gate1_confirmed=True,
                gate2_passed=False,
                kpis={"known_corridors": sorted(ctx.corridors.keys())},
                audit_id=entry.audit_id,
                timestamp=entry.timestamp,
            )

        # Gate 2: Trigger Module 4 SimPy/Mesa co-simulation over HTTP
        use_perturbation_run = (
            payload.action_type in ("hold", "breakdown_test", "headway_check")
            or payload.delay_hrs > 0.0
            or payload.breakdown_at_km is not None
            or payload.force_headway_s is not None
        )

        sim_preview_params: Optional[dict] = None
        client_kwargs = {"timeout": 30.0}
        if self.http_transport is not None:
            client_kwargs["transport"] = self.http_transport
        async with httpx.AsyncClient(**client_kwargs) as client:
            try:
                if not use_perturbation_run:
                    sim_input = {
                        "train_agent": payload.target_train_id,
                        "route_override": payload.proposed_route_id,
                        "wagons": payload.allocated_wagons,
                        "max_sim_seconds": 20,
                    }
                    resp = await client.post(self.simulator_url, json=sim_input)
                    resp.raise_for_status()
                    sim_results = resp.json()
                    headway_violations = int(sim_results.get("headway_safety_violations", 0))
                    hazard_location = sim_results.get("hazard_location")
                    delay_delta_pct = float(sim_results.get("delay_reduction_percentage", 0.0))
                    eta = float(sim_results.get("estimated_arrival_time", 0.0))
                    sim_preview_params = {
                        "n_cargos": 30,
                        "loco_type": payload.loco_type,
                        "simulate_yard": True,
                        "mitigated": True,
                        "inject_breakdown": False,
                        "force_headway_s": None,
                        "reroute_train_id": payload.target_train_id,
                        "reroute_segment_id": payload.proposed_route_id,
                    }
                else:
                    sim_req = {
                        "n_cargos": 30,
                        "loco_type": payload.loco_type,
                        "simulate_yard": True,
                        "mitigated": payload.action_type != "breakdown_test",
                        "inject_breakdown": payload.action_type == "breakdown_test" or payload.breakdown_at_km is not None,
                        "breakdown_train_id": payload.target_train_id if (payload.action_type == "breakdown_test" or payload.breakdown_at_km is not None) else None,
                        "breakdown_at_km": payload.breakdown_at_km or 30.0,
                        "inject_delay_train_id": payload.target_train_id if payload.delay_hrs > 0 else None,
                        "delay_hrs": payload.delay_hrs,
                        "force_headway_s": payload.force_headway_s,
                    }
                    sim_url = f"{self.module4_base_url}/api/v1/sim/run"
                    resp = await client.post(sim_url, json=sim_req)
                    resp.raise_for_status()
                    full_sim = resp.json()
                    safety_events = full_sim.get("safety_events", [])
                    headway_violations = len(safety_events)
                    hazard_location = safety_events[0]["location"] if safety_events else None
                    target_info = next(
                        (t for t in full_sim.get("trains", []) if t["train_id"] == payload.target_train_id),
                        None,
                    )
                    eta = float(target_info["arrive_hrs"]) if target_info else 0.0
                    delay_delta_pct = 0.0
                    sim_preview_params = sim_req
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Simulation service unavailable: {exc}",
                ) from exc

        kpis = {
            "headway_safety_violations": headway_violations,
            "hazard_location": hazard_location,
            "delay_reduction_pct": round(delay_delta_pct, 2),
            "new_eta": round(eta, 2),
        }

        if headway_violations > 0:
            reason = (
                f"Proximity / headway hazard detected ({headway_violations} violations) "
                f"at {hazard_location or 'corridor segment'}."
            )
            entry = self._record_audit(
                payload,
                status="REJECTED_BY_SIMULATOR",
                reason=reason,
                gate1=True,
                gate2=False,
                kpis=kpis,
            )
            return TriageValidationResponse(
                status="REJECTED_BY_SIMULATOR",
                reason=reason,
                gate1_confirmed=True,
                gate2_passed=False,
                kpis=kpis,
                audit_id=entry.audit_id,
                timestamp=entry.timestamp,
                sim_preview_params=sim_preview_params,
            )

        reason = "Physical safety bounds verified by Module 4 SimPy/Mesa sandbox. Zero headway violations."
        entry = self._record_audit(
            payload,
            status="APPROVED_FOR_DISPATCH",
            reason=reason,
            gate1=True,
            gate2=True,
            kpis=kpis,
        )
        return TriageValidationResponse(
            status="APPROVED_FOR_DISPATCH",
            reason=reason,
            gate1_confirmed=True,
            gate2_passed=True,
            kpis=kpis,
            audit_id=entry.audit_id,
            timestamp=entry.timestamp,
            sim_preview_params=sim_preview_params,
        )
