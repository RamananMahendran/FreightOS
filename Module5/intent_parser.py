"""Module 5 Structured Command Intent Parser & Anti-Hallucination Grounding Filter."""
from __future__ import annotations

import re
from typing import List, Optional
import uuid

from .graph_rag import OperationalContext
from .llm_client import OllamaClient
from .schemas import ParsedCommandIntent

_ACTION_KEYWORDS = re.compile(
    r"\b(reroute|re-route|divert|route\s+via|bypass|hold|delay|stall|breakdown|headway|dispatch|validate|simulate)\b",
    re.IGNORECASE,
)
_TRAIN_RE = re.compile(r"\b(TRAIN_[A-Z0-9_]+|T\d+)\b", re.IGNORECASE)
_CORRIDOR_RE = re.compile(r"\b(CORRIDOR_[A-Z0-9_]+|BYPASS[_ ]?[A-Z0-9_]+|ROUTE_[A-Z0-9_]+)\b", re.IGNORECASE)
_WAGON_RE = re.compile(r"\b(W\d+|WAGON[_-]?\d+|BOXNHL[_-]?\d+|BCNHL[_-]?\d+|BTPN[_-]?\d+)\b", re.IGNORECASE)
_LOCO_RE = re.compile(r"\b(WAG[_-]?9|WAG[_-]?12B|WDG[_-]?4D)\b", re.IGNORECASE)
_HOURS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)\b", re.IGNORECASE)
_MINS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes)\b", re.IGNORECASE)
_SECS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", re.IGNORECASE)
_KM_RE = re.compile(r"(?:at\s+)?km\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*km\b", re.IGNORECASE)


def _normalize_loco(raw: Optional[str]) -> str:
    if not raw:
        return "WAG_9"
    clean = raw.upper().replace("-", "_")
    if "12B" in clean:
        return "WAG_12B"
    if "WDG" in clean:
        return "WDG_4D"
    return "WAG_9"


def _normalize_route(raw: str) -> str:
    return re.sub(r"\s+", "_", raw.strip().upper())


def _is_question_only(text: str) -> bool:
    t = text.strip().lower()
    if _ACTION_KEYWORDS.search(t):
        # e.g., "Can we reroute..." or "Explain headway rule"
        if t.startswith(("explain ", "what is ", "why ", "how does ", "which ", "list ", "show ")):
            # Allow explicit test/simulate/reroute imperatives even with "show", else treat as query
            if not re.search(r"\b(reroute|re-route|divert|hold|delay|inject|simulate)\b", t):
                return True
        return False
    return True


def _validate_grounding(
    intent: ParsedCommandIntent,
    ctx: OperationalContext,
) -> ParsedCommandIntent:
    """Anti-Hallucination Gate 0: verifies parsed train IDs and route references against ground truth."""
    errors: List[str] = []
    warnings: List[str] = []
    known_trains = sorted(ctx.trains.keys())
    known_corridors = sorted(ctx.corridors.keys())

    if not intent.target_train_id:
        errors.append(
            "No target train ID identified. Specify an active train ID "
            f"(e.g., {', '.join(known_trains[:3])})."
        )
    elif intent.target_train_id not in ctx.trains:
        errors.append(
            f"Hallucinated or unknown train ID '{intent.target_train_id}'. "
            f"Active fleet contains: {', '.join(known_trains)}."
        )

    if not intent.proposed_route_id:
        if intent.target_train_id and intent.target_train_id in ctx.trains:
            intent.proposed_route_id = ctx.trains[intent.target_train_id]["segment_id"]
            warnings.append(
                f"No explicit route specified; defaulted to train's assigned corridor '{intent.proposed_route_id}'."
            )
        else:
            errors.append("No route or corridor ID identified.")
    else:
        route_ok = (
            intent.proposed_route_id in ctx.corridors
            or intent.proposed_route_id.startswith(("BYPASS", "CORRIDOR_BYPASS", "ROUTE_BYPASS"))
            or intent.proposed_route_id in ctx.stations_by_id
        )
        if not route_ok:
            errors.append(
                f"Unknown route '{intent.proposed_route_id}'. Expected one of active corridors "
                f"({', '.join(known_corridors)}) or a valid BYPASS_* override."
            )
        elif intent.proposed_route_id not in ctx.corridors:
            warnings.append(
                f"'{intent.proposed_route_id}' is a synthetic bypass override not currently in freight_network; "
                "Module 4 will validate physical headway bounds against it."
            )

    intent.grounding_errors = errors
    intent.grounding_warnings = warnings
    intent.grounding_valid = len(errors) == 0
    return intent


class IntentParser:
    """Extracts structured dispatch intents from natural language using Ollama + deterministic validation."""

    def __init__(self, llm: Optional[OllamaClient] = None):
        self.llm = llm or OllamaClient()

    def _heuristic_extract(self, query: str, ctx: OperationalContext) -> ParsedCommandIntent:
        pid = uuid.uuid4().hex[:10]
        if _is_question_only(query):
            return ParsedCommandIntent(
                proposal_id=pid,
                is_action_command=False,
                action_type="query",
                grounding_valid=True,
                requires_confirmation=False,
                summary="Informational Graph-RAG query",
            )

        q_low = query.lower()
        if any(w in q_low for w in ("breakdown", "stall", "failure")):
            action_type = "breakdown_test"
        elif "headway" in q_low:
            action_type = "headway_check"
        elif any(w in q_low for w in ("hold", "delay")):
            action_type = "hold"
        elif any(w in q_low for w in ("reroute", "re-route", "divert", "bypass", "via")):
            action_type = "reroute"
        else:
            action_type = "dispatch"

        train_match = _TRAIN_RE.search(query)
        target_train = train_match.group(1).upper() if train_match else None

        corridor_match = _CORRIDOR_RE.search(query)
        proposed_route = _normalize_route(corridor_match.group(1)) if corridor_match else None
        if proposed_route is None and target_train and target_train in ctx.trains:
            proposed_route = ctx.trains[target_train]["segment_id"]

        wagons = [w.upper() for w in _WAGON_RE.findall(query) if not w.upper().startswith("TRAIN_")]
        loco_m = _LOCO_RE.search(query)
        loco_type = _normalize_loco(loco_m.group(1) if loco_m else None)

        delay_hrs = 0.0
        if action_type == "hold":
            hm = _HOURS_RE.search(query)
            mm = _MINS_RE.search(query)
            if hm:
                delay_hrs = float(hm.group(1))
            elif mm:
                delay_hrs = round(float(mm.group(1)) / 60.0, 3)
            else:
                delay_hrs = 0.5

        breakdown_km: Optional[float] = None
        if action_type == "breakdown_test":
            km_m = _KM_RE.search(query)
            breakdown_km = float(km_m.group(1) or km_m.group(2)) if km_m else 30.0

        force_hw_s: Optional[float] = None
        if action_type == "headway_check":
            sm = _SECS_RE.search(query)
            mm = _MINS_RE.search(query)
            if sm:
                force_hw_s = float(sm.group(1))
            elif mm:
                force_hw_s = float(mm.group(1)) * 60.0
            else:
                force_hw_s = 30.0

        intent = ParsedCommandIntent(
            proposal_id=pid,
            is_action_command=True,
            action_type=action_type,
            target_train_id=target_train,
            proposed_route_id=proposed_route,
            allocated_wagons=wagons,
            delay_hrs=delay_hrs,
            breakdown_at_km=breakdown_km,
            force_headway_s=force_hw_s,
            loco_type=loco_type,
            requires_confirmation=True,
            summary=f"{action_type.replace('_', ' ').title()} on {target_train or 'UNKNOWN'} via {proposed_route or 'UNSPECIFIED'}",
        )
        return _validate_grounding(intent, ctx)

    async def parse(self, query: str, ctx: OperationalContext, use_llm: bool = True) -> ParsedCommandIntent:
        """Parses query deterministically, optionally enriching action fields via local Ollama."""
        base = self._heuristic_extract(query, ctx)
        if not base.is_action_command or not use_llm:
            return base

        # Use Ollama phi3:latest to refine fields (e.g. phrasing nuances) while preserving explicit IDs
        fleet_ids = ", ".join(sorted(ctx.trains.keys()))
        corridor_ids = ", ".join(sorted(ctx.corridors.keys()))
        system = (
            "Extract a FreightOS dispatch command into strict JSON with keys: "
            "action_type ('reroute'|'hold'|'breakdown_test'|'headway_check'|'dispatch'), "
            "target_train_id (string or null), proposed_route_id (string or null), "
            "allocated_wagons (list of strings), delay_hrs (number), breakdown_at_km (number or null), "
            "force_headway_s (number or null). Never invent IDs not mentioned in the user message."
        )
        prompt = (
            f"Active Trains: {fleet_ids}\nActive Corridors: {corridor_ids}\n"
            f"Command: {query}\nReturn JSON only:"
        )
        llm_json = await self.llm.generate_json(prompt=prompt, system=system, timeout=15.0)
        if llm_json:
            if not base.target_train_id and isinstance(llm_json.get("target_train_id"), str):
                base.target_train_id = llm_json["target_train_id"].strip().upper()
            if not base.proposed_route_id and isinstance(llm_json.get("proposed_route_id"), str):
                base.proposed_route_id = _normalize_route(llm_json["proposed_route_id"])
            if not base.allocated_wagons and isinstance(llm_json.get("allocated_wagons"), list):
                base.allocated_wagons = [str(w).upper() for w in llm_json["allocated_wagons"] if w]
            base = _validate_grounding(base, ctx)
        return base
