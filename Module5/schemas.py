"""Module 5 Pydantic V2 schemas for Graph-RAG Copilot and the Two-Gate Systemic Triage Gatekeeper."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class CopilotCommandPayload(BaseModel):
    """Gatekeeper validation payload matching Spec Section 6.7."""
    run_id: str = Field(min_length=1, pattern=r"^[a-f0-9]{12}$")
    operator_id: str = Field(..., examples=["OP_DISPATCH_01"])
    command_intent: str = Field(..., examples=["Reroute TRAIN_BCNHL_001 via CORRIDOR_BYPASS_B"])
    target_train_id: str = Field(..., examples=["TRAIN_BCNHL_001"])
    proposed_route_id: str = Field(..., examples=["CORRIDOR_BYPASS_B"])
    allocated_wagons: List[str] = Field(default_factory=list)
    operator_confirmed_intent: bool = False
    # Optional rich operational overrides parsed by Copilot or edited by operator
    action_type: Literal["reroute", "hold", "breakdown_test", "headway_check", "dispatch"] = "reroute"
    delay_hrs: float = Field(default=0.0, ge=0.0, le=12.0)
    breakdown_at_km: Optional[float] = Field(default=None, ge=1.0, le=300.0)
    force_headway_s: Optional[float] = Field(default=None, ge=10.0, le=1800.0)
    loco_type: Optional[Literal["WAG_9", "WAG_12B", "WDG_4D"]] = None


class ParsedCommandIntent(BaseModel):
    """Structured dispatch intent extracted from natural language + entity grounding checks."""
    run_id: Optional[str] = None
    proposal_id: str
    is_action_command: bool
    action_type: Literal["query", "reroute", "hold", "breakdown_test", "headway_check", "dispatch"]
    target_train_id: Optional[str] = None
    proposed_route_id: Optional[str] = None
    allocated_wagons: List[str] = Field(default_factory=list)
    delay_hrs: float = 0.0
    breakdown_at_km: Optional[float] = None
    force_headway_s: Optional[float] = None
    loco_type: Optional[Literal["WAG_9", "WAG_12B", "WDG_4D"]] = None
    grounding_valid: bool = True
    grounding_errors: List[str] = Field(default_factory=list)
    grounding_warnings: List[str] = Field(default_factory=list)
    requires_confirmation: bool = False
    summary: str = ""


class RetrievedFact(BaseModel):
    """A single grounded fact/context chunk retrieved from Graph-RAG or live fleet state."""
    source: str
    kind: str
    score: float
    title: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CopilotChatRequest(BaseModel):
    run_id: Optional[str] = Field(default=None, pattern=r"^[a-f0-9]{12}$")
    query: str = Field(..., min_length=1)
    operator_id: str = "OP_DISPATCH_01"
    use_llm: bool = True
    n_cargos: int = Field(default=30, ge=5, le=200)


class CopilotChatResponse(BaseModel):
    answer: str
    mode: Literal["query", "action_proposal"]
    llm_backend: str
    cypher_executed: Optional[str] = None
    retrieved_context: List[RetrievedFact] = Field(default_factory=list)
    parsed_intent: Optional[ParsedCommandIntent] = None


class TriageValidationResponse(BaseModel):
    status: Literal["APPROVED_FOR_DISPATCH", "REJECTED_BY_SIMULATOR", "REJECTED_HALLUCINATION"]
    reason: str
    gate1_confirmed: bool
    gate2_passed: bool
    kpis: Dict[str, Any] = Field(default_factory=dict)
    audit_id: str
    timestamp: str
    run_id: str
    evaluated_run_id: Optional[str] = None


class AuditEntry(BaseModel):
    run_id: Optional[str] = None
    evaluated_run_id: Optional[str] = None
    audit_id: str
    timestamp: str
    operator_id: str
    command_intent: str
    target_train_id: str
    proposed_route_id: str
    action_type: str
    gate1_confirmed: bool
    gate2_passed: bool
    status: str
    reason: str
    kpis: Dict[str, Any] = Field(default_factory=dict)
