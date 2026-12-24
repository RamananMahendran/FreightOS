"""Module 5 Systemic Triage Gatekeeper (Two-Gate Hallucination Filter + Audit Trail)."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Deque, List, Optional
import uuid

from fastapi import HTTPException
import httpx

from Module4.schemas import RunValidationResult

from .graph_rag import GraphRAGEngine, OperationalContext
from .schemas import AuditEntry, CopilotCommandPayload, TriageValidationResponse

MODULE4_BASE_URL = os.getenv("MODULE4_BASE_URL", "http://127.0.0.1:8004").rstrip("/")
SIMULATOR_ENGINE_URL = os.getenv("SIMULATOR_ENGINE_URL", f"{MODULE4_BASE_URL}/execute-co-sim")
AUDIT_LOG_PATH = Path(os.getenv("FREIGHTOS_AUDIT_PATH", Path(__file__).resolve().parent / "audit_log.jsonl"))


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
        evaluated_run_id: Optional[str] = None,
    ) -> AuditEntry:
        entry = AuditEntry(
            audit_id=f"AUD-{uuid.uuid4().hex[:8].upper()}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            operator_id=payload.operator_id,
            run_id=payload.run_id,
            evaluated_run_id=evaluated_run_id,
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

    async def run_context(self, run_id: str) -> OperationalContext:
        async with httpx.AsyncClient(timeout=30, transport=self.http_transport) as client:
            try:
                resp = await client.get(f"{self.module4_base_url}/api/v1/sim/runs/{run_id}/context")
                resp.raise_for_status()
                snapshot = resp.json()
                if snapshot["run_id"] != run_id:
                    raise ValueError("Simulator returned a different run.")
                return self.rag.context_from_snapshot(snapshot)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    raise HTTPException(404, "The displayed run expired. Run the simulation again.") from exc
                raise HTTPException(503, "Simulator context unavailable.") from exc
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                raise HTTPException(503, "Simulator context unavailable.") from exc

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

        request = {
            "run_id": payload.run_id,
            "train_agent": payload.target_train_id,
            "route_override": payload.proposed_route_id,
            "wagons": payload.allocated_wagons,
            "loco_type": payload.loco_type,
            "delay_hrs": payload.delay_hrs,
            "breakdown_at_km": payload.breakdown_at_km,
            "force_headway_s": payload.force_headway_s,
        }
        if payload.action_type == "breakdown_test" and payload.breakdown_at_km is None:
            request["breakdown_at_km"] = 30.0
        if payload.action_type == "hold" and not payload.delay_hrs:
            raise HTTPException(422, "Specify the duration of the proposed hold.")
        if payload.action_type == "headway_check" and payload.force_headway_s is None:
            raise HTTPException(422, "Specify the headway to test.")

        evaluated_id = None
        kpis = {}
        async with httpx.AsyncClient(timeout=30, transport=self.http_transport) as client:
            try:
                resp = await client.post(self.simulator_url, json=request)
                if resp.status_code == 404:
                    raise HTTPException(404, "The displayed run expired. Run the simulation again.")
                if resp.status_code == 422:
                    reason = str(resp.json()["detail"])
                    status = "REJECTED_HALLUCINATION"
                else:
                    resp.raise_for_status()
                    result = RunValidationResult.model_validate(resp.json(), strict=True)
                    if result.run_id != payload.run_id:
                        raise ValueError("Simulator evaluated a different source run.")
                    evaluated_id = result.evaluated_run_id
                    kpis = {
                        "headway_safety_violations": result.headway_safety_violations,
                        "hazard_location": result.hazard_location,
                        "delay_reduction_pct": round(result.delay_reduction_percentage, 2),
                        "new_eta": round(result.estimated_arrival_time, 2),
                        "tier1_passed": result.tier1_passed,
                        "verdict": result.verdict,
                        "coverage_status": result.coverage_status,
                        "resource_conflicts": result.resource_conflicts,
                    }
                    passed = (result.tier1_passed and result.verdict == "ACCEPT" and result.headway_safety_violations == 0
                              and result.resource_conflicts == 0 and result.coverage_status != "incomplete")
                    status = "APPROVED_FOR_DISPATCH" if passed else "REJECTED_BY_SIMULATOR"
                    reason = (
                        "Plan feasibility and simulation checks passed." if passed else
                        f"Feasibility {'passed' if result.tier1_passed else 'failed'}. "
                        f"Simulation verdict {result.verdict} with {result.headway_safety_violations} headway violations."
                        f" Passenger coverage: {result.coverage_status}."
                    )
            except httpx.HTTPError as exc:
                raise HTTPException(503, "Simulation service unavailable.") from exc
            except (ValueError, KeyError, TypeError) as exc:
                raise HTTPException(502, "Incomplete or mismatched simulator verdict.") from exc

        approved = status == "APPROVED_FOR_DISPATCH"
        entry = self._record_audit(payload, status, reason, True, approved, kpis, evaluated_id)
        return TriageValidationResponse(
            status=status, reason=reason, gate1_confirmed=True, gate2_passed=approved,
            kpis=kpis, audit_id=entry.audit_id, timestamp=entry.timestamp,
            run_id=payload.run_id, evaluated_run_id=evaluated_id,
        )
