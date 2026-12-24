"""Reproduce Module 3 comparison on the same 30-cargo dispatch window."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Module3.run_module3 import (
    build_track_infrastructure,
    fetch_actual_cargos_from_module2,
    provision_fleet_for_corridors,
)
from Module3.optimizer import FreightHeuristicSolverImproved
from Module3.milp_solver import ExactMILPSolver


def metrics(result, trains, cargos, min_utilization):
    allocation = result["best_solution"]["allocation"]
    assigned = [c for c in cargos if allocation.get(c["id"]) is not None]
    loads = {
        t["id"]: sum(c["weight"] for c in assigned if allocation[c["id"]] == t["id"])
        for t in trains
    }
    used = [t for t in trains if loads[t["id"]] > 0]
    below_floor = [
        t["id"] for t in used
        if loads[t["id"]] / t["max_capacity_tons"] < min_utilization - 1e-9
    ]
    return {
        "status": result.get("status", "Completed"),
        "solve_seconds": result["execution_time_seconds"],
        "objective": result["best_fitness"],
        "iterations": result.get("iterations_completed"),
        "assigned": len(assigned),
        "shipped_tonnes": round(sum(c["weight"] for c in assigned), 2),
        "trains_used": len(used),
        "below_60pct_floor": len(below_floor),
        "train_utilization_pct": {
            t["id"]: round(100 * loads[t["id"]] / t["max_capacity_tons"], 3)
            for t in used
        },
    }


def main():
    cargos = fetch_actual_cargos_from_module2()[:30]
    trains = provision_fleet_for_corridors(cargos)
    segments = build_track_infrastructure(trains)
    result = {
        "instance": {
            "cargos": len(cargos),
            "trains": len(trains),
            "corridors": len(segments),
            "demand_tonnes": round(sum(c["weight"] for c in cargos), 2),
            "source": "Module2/data/forecasted_cargos.json, first 30 records",
            "route_sources": sorted(set(s["route_source"] for s in segments)),
        }
    }
    ga = FreightHeuristicSolverImproved(
        trains, cargos, segments, max_iterations=200, convergence_patience=20, seed=42
    ).solve()
    result["hybrid_ga_opt"] = metrics(ga, trains, cargos, 0.6)
    for label, floor in (("milp_configured_60pct", 0.6), ("milp_relaxed_0pct", 0.0)):
        milp = ExactMILPSolver(
            trains, cargos, segments, time_limit_sec=60,
            min_utilization_fraction=floor,
        ).solve()
        result[label] = metrics(milp, trains, cargos, 0.6)
    path = Path(__file__).with_name("module3_metrics_2026-12-18.json")
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
