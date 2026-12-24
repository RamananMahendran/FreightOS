"""FastAPI Service for FreightOS Module 5: Graph-RAG Copilot & Two-Gate Gatekeeper."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from .gatekeeper import GatekeeperService, MODULE4_BASE_URL
from .graph_rag import GraphRAGEngine
from .intent_parser import IntentParser
from .llm_client import OllamaClient
from .schemas import (
    AuditEntry,
    CopilotChatRequest,
    CopilotChatResponse,
    CopilotCommandPayload,
    TriageValidationResponse,
)

app = FastAPI(
    title="FreightOS Module 5 - Safe Copilot & Gatekeeper Service",
    description="Graph-RAG Operational Copilot guarded by Two-Gate Intent Confirmation & Module 4 Co-Simulation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_llm_client = OllamaClient()
_rag_engine = GraphRAGEngine(llm=_llm_client)
_intent_parser = IntentParser(llm=_llm_client)
_gatekeeper = GatekeeperService(rag=_rag_engine)


def _check_module4_status() -> dict:
    try:
        with httpx.Client(timeout=1.5) as client:
            r = client.get(f"{MODULE4_BASE_URL}/health")
            if r.status_code == 200:
                return {"reachable": True, **r.json()}
    except Exception as exc:
        return {"reachable": False, "error": str(exc)}
    return {"reachable": False}


@app.get("/health")
def health() -> dict:
    ollama = _llm_client.status()
    m4 = _check_module4_status()
    return {
        "status": "online",
        "ollama": ollama,
        "module4": m4,
        "audit_entries": len(_gatekeeper.get_audit_log()),
    }


@app.get("/api/v1/copilot/context")
def get_copilot_context(n_cargos: int = 30) -> dict:
    ctx = _rag_engine.load_context(n_cargos=n_cargos)
    return {
        "network_source": ctx.network_source,
        "verdict": ctx.verdict,
        "trains": list(ctx.trains.values()),
        "corridors": list(ctx.corridors.values()),
        "commodities": list(ctx.commodities.values()),
        "stations_count": len(ctx.stations_by_id),
        "ollama": _llm_client.status(),
    }


@app.get("/api/v1/copilot/audit", response_model=List[AuditEntry])
def get_audit_log() -> List[AuditEntry]:
    return _gatekeeper.get_audit_log()


@app.post("/api/v1/copilot/chat", response_model=CopilotChatResponse)
async def copilot_chat(req: CopilotChatRequest) -> CopilotChatResponse:
    ctx = await _gatekeeper.run_context(req.run_id) if req.run_id else _rag_engine.load_context(n_cargos=req.n_cargos)
    parsed = await _intent_parser.parse(req.query, ctx, use_llm=req.use_llm)

    if parsed.is_action_command:
        if req.run_id is None:
            raise HTTPException(422, "Select a dashboard run before staging a command.")
        parsed.run_id = req.run_id
        cypher, retrieved = _rag_engine.retrieve(req.query, ctx, top_k=4, use_embeddings=req.use_llm)
        if not parsed.grounding_valid:
            ans = (
                "Cannot stage dispatch command due to entity grounding errors:\n"
                + "\n".join(f"• {e}" for e in parsed.grounding_errors)
            )
        else:
            ans = (
                f"Parsed dispatch intent for **{parsed.target_train_id}** on **{parsed.proposed_route_id}** "
                f"({parsed.action_type}). Review and confirm Gate 1 below to run Module 4 physical safety verification."
            )
        llm_status = _llm_client.status()
        backend = f"ollama:{llm_status['active_model']}" if (req.use_llm and llm_status["available"]) else "grounded_fallback"
        return CopilotChatResponse(
            answer=ans,
            mode="action_proposal",
            llm_backend=backend,
            cypher_executed=cypher,
            retrieved_context=retrieved,
            parsed_intent=parsed,
        )

    ans, backend, cypher, retrieved, _ = await _rag_engine.answer_query(
        query=req.query,
        ctx=ctx,
        use_llm=req.use_llm,
    )
    return CopilotChatResponse(
        answer=ans,
        mode="query",
        llm_backend=backend,
        cypher_executed=cypher,
        retrieved_context=retrieved,
        parsed_intent=None,
    )


@app.post("/api/v1/triage-validation", response_model=TriageValidationResponse)
async def validate_copilot_command(payload: CopilotCommandPayload) -> TriageValidationResponse:
    """Two-Gate Systemic Triage Gatekeeper endpoint matching Spec Section 6.7."""
    return await _gatekeeper.validate(payload)
