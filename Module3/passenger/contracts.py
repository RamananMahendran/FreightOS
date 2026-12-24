"""Versioned data contracts shared by scheduling and independent verification.

All times are hours from epoch (an offset-aware ISO timestamp). Physical line
assignments and clearance defaults are simulation assumptions, not signalling rules.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Resource(Record):
    id: str
    length_km: float = Field(gt=0)
    clearance_hrs: float = Field(default=0.04, ge=0)
    kind: Literal["section", "holding"] = "section"
    capacity: int = Field(default=1, ge=1)
    conflict_groups: list[str] = Field(default_factory=list)
    path: list[list[float]] = Field(default_factory=list)


class RouteLeg(Record):
    resource_id: str
    duration_hrs: float = Field(gt=0)
    direction: int = Field(default=1, ge=-1, le=1)
    holding_after: str | None = None


class Movement(Record):
    train_id: str
    resource_id: str
    enter_hrs: float
    exit_hrs: float
    direction: int = Field(default=1, ge=-1, le=1)
    service_type: Literal["freight", "passenger"] = "freight"

    @model_validator(mode="after")
    def ordered(self):
        if self.exit_hrs <= self.enter_hrs:
            raise ValueError("Movement must have positive duration")
        return self


class Forecast(Record):
    resource_id: str
    origin_hrs: float
    horizon_hrs: float = Field(gt=0)
    expected_delay_hrs: float = Field(ge=0)
    upper_delay_hrs: float = Field(ge=0)

    @model_validator(mode="after")
    def quantiles(self):
        if self.upper_delay_hrs < self.expected_delay_hrs:
            raise ValueError("Upper delay must cover expected delay")
        return self


class PassengerContext(Record):
    schema_version: Literal[1] = 1
    epoch: str = "2023-07-17T00:00:00+05:30"
    horizon_hrs: float = Field(default=24, gt=0)
    cutoff_hrs: float = Field(default=0, ge=0)
    resources: list[Resource]
    routes: dict[str, list[RouteLeg]]
    # Only planned/observed information is sent to the optimizer.
    reservations: list[Movement] = Field(default_factory=list)
    forecasts: list[Forecast] = Field(default_factory=list)
    coverage: Literal["complete_model", "incomplete"] = "incomplete"
    gaps: list[str] = Field(default_factory=list)
    provenance: dict = Field(default_factory=dict)
    forecast_status: str = "timetable_only"
    model_version: str | None = None

    @model_validator(mode="after")
    def consistent(self):
        if datetime.fromisoformat(self.epoch).utcoffset() is None:
            raise ValueError("Scenario epoch requires a timezone")
        resources = {r.id: r for r in self.resources}
        if len(resources) != len(self.resources):
            raise ValueError("Duplicate resource ID")
        if self.cutoff_hrs >= self.horizon_hrs:
            raise ValueError("Observation cutoff must precede horizon")
        for tid, legs in self.routes.items():
            if not legs:
                raise ValueError(f"Empty route: {tid}")
            for leg in legs:
                if leg.resource_id not in resources:
                    raise ValueError(f"Unmapped resource: {leg.resource_id}")
                if leg.holding_after and (leg.holding_after not in resources or resources[leg.holding_after].kind != "holding"):
                    raise ValueError("Unknown holding resource")
        for m in self.reservations:
            if m.resource_id not in resources or m.service_type != "passenger":
                raise ValueError("Invalid passenger reservation")
        for f in self.forecasts:
            if f.resource_id not in resources or f.origin_hrs > self.cutoff_hrs:
                raise ValueError("Unmapped or future forecast")
        if self.coverage == "complete_model" and self.gaps:
            raise ValueError("Coverage gaps cannot be marked complete")
        return self
