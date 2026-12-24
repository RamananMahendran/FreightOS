"""
FreightOS Module 3 Driver: Real Module 2 Ingestion & Operational Optimization.
Ingests actual 14-day forecasted cargo demands from Module 2, provisions rakes
for active corridors, and runs the Hybrid Elitist GA+OPT solver and V2V planner.
"""

import sys
import os
import json
import math
import httpx
from pathlib import Path
from threading import Lock
import pandas as pd

# --- Cross-Module Path Setup ---
MODULE3_DIR = Path(__file__).resolve().parent
if str(MODULE3_DIR.parent) not in sys.path:
    sys.path.insert(0, str(MODULE3_DIR.parent))

from Module2 import forecast_store

if __package__:
    from .optimizer import FreightHeuristicSolverImproved
    from .virtual_coupling import VirtualCouplingPlanner
else:
    from optimizer import FreightHeuristicSolverImproved
    from virtual_coupling import VirtualCouplingPlanner

_generation_lock = Lock()


def fetch_actual_cargos_from_module2() -> list:
    """Use the same published forecast on a clean start and subsequent runs."""
    path = forecast_store.FORECAST_FILE
    with _generation_lock:
        if not path.exists():
            from Module2.demand_pipeline_version3 import generate_module2_cargos

            print(f"Generating missing Module 2 forecast at {path}...")
            generate_module2_cargos(n_corridors=4, epochs=10)

    print(f"Loading forecasted cargos from {path}...")
    with path.open(encoding="utf-8") as stream:
        raw_cargos = json.load(stream)

    if not raw_cargos:
        raise ValueError("Module 2 returned 0 forecasted cargos.")

    # Determine horizon start date to compute relative due_date_offset_hrs
    dates = [c["due_date"] for c in raw_cargos if "due_date" in c]
    base_date = pd.to_datetime(min(dates)) if dates else pd.Timestamp.today().normalize()

    processed_cargos = []
    for c in raw_cargos:
        due_dt = pd.to_datetime(c["due_date"])
        # Compute operational due date in hours from start of schedule window
        offset_hrs = max(24.0, (due_dt - base_date).total_seconds() / 3600.0)
        
        processed_cargos.append({
            "id": c["id"],
            "origin": c["origin"],
            "destination": c["destination"],
            "commodity": c["commodity"],
            "weight": float(c["weight"]),
            "priority": float(c.get("priority", 0.7)),
            "due_date_offset_hrs": round(offset_hrs, 1),
        })

    print(f"✅ Ingested {len(processed_cargos)} actual cargo demands across corridors.")
    return processed_cargos


def provision_fleet_for_corridors(cargos: list) -> list:
    """
    Provisions realistic freight rakes (e.g., standard Indian Railways BCNHL / BOXNHL)
    tailored to the origin-destination corridor pairs identified in Module 2.
    """
    # Extract unique corridors from actual cargo demand
    corridor_pairs = sorted(list(set((c["origin"], c["destination"]) for c in cargos)))
    trains = []

    rake_templates = [
        {"type": "BCNHL", "capacity": 2600.0, "priority": 0.85, "offset": 1.0},
        {"type": "BOXNHL", "capacity": 2800.0, "priority": 0.90, "offset": 1.4},   # Convoy candidate (< 30 min)
        {"type": "BTPN", "capacity": 2400.0, "priority": 0.80, "offset": 3.0},
    ]

    rake_counter = 1
    for origin, dest in corridor_pairs:
        corridor_cargos = [c for c in cargos if c["origin"] == origin and c["destination"] == dest]
        total_tonnage = sum(c["weight"] for c in corridor_cargos)
        
        # Provision at least 2 rakes per corridor, adding more for heavy volume
        rakes_needed = max(2, min(4, int(total_tonnage // 1500) + 1))
        
        for r_idx in range(rakes_needed):
            tmpl = rake_templates[r_idx % len(rake_templates)]
            trains.append({
                "id": f"TRAIN_{tmpl['type']}_{rake_counter:03d}",
                "origin": origin,
                "destination": dest,
                "wagon_type": tmpl["type"],
                "max_capacity_tons": tmpl["capacity"],
                "priority": tmpl["priority"],
                "ready_time_hrs": tmpl["offset"] + (r_idx * 0.4),  # Staggered departure windows
                "segment_id": f"CORRIDOR_{len(origin)}_{origin}_{dest}",
            })
            rake_counter += 1

    print(f"🚆 Provisioned {len(trains)} active freight rakes across {len(corridor_pairs)} operational corridors.")
    return trains


def build_track_infrastructure(trains: list) -> list:
    """
    Defines segment traversing times and safety headway bounds for each corridor.
    """
    routes = {t["segment_id"]: (t["origin"], t["destination"]) for t in trains}
    url = os.getenv("MODULE1_BASE_URL", "http://127.0.0.1:8000").rstrip("/") + "/api/v1/route"
    snapshot = None
    segments = []
    with httpx.Client(timeout=5.0) as client:
        for segment_id, (origin, destination) in sorted(routes.items()):
            if snapshot is None:
                try:
                    response = client.post(url, json={"origin_station_id": origin, "destination_station_id": destination})
                    response.raise_for_status()
                except (httpx.ConnectError, httpx.TimeoutException):
                    path = MODULE3_DIR.parent / "Module4/data/chennai_freight_network.json"
                    snapshot = json.loads(path.read_text(encoding="utf-8"))["corridors"]
            if snapshot is not None:
                route = snapshot.get(f"{origin}->{destination}") or snapshot.get(f"{destination}->{origin}")
                if route is None:
                    raise ValueError(f"No offline route for {origin} to {destination}. Start Module 1.")
                distance = route["distance_km"]
                speed = 80.0  # Snapshot contains distances only.
                travel_hours = distance / speed
                speed_sections = []
                source = "osm_snapshot_assumed_speed"
            else:
                route = response.json()
                distance = route["total_distance_km"]
                legs = [step for step in route["path"] if step["segment_distance_km"] > 0]
                if not legs:
                    raise ValueError(f"Module 1 returned no traversable legs for {segment_id}")
                speeds = [leg["speed_limit_kmh"] for leg in legs]
                if not all(math.isfinite(v) and v > 0 for v in speeds):
                    raise ValueError(f"Invalid Module 1 speed for {segment_id}")
                travel_hours = sum(leg["segment_distance_km"] / leg["speed_limit_kmh"] for leg in legs)
                speed = max(speeds)
                speed_sections = []
                for leg in legs:
                    limit = leg["speed_limit_kmh"]
                    if speed_sections and speed_sections[-1]["speed_limit_kmh"] == limit:
                        speed_sections[-1]["distance_km"] += leg["segment_distance_km"]
                    else:
                        speed_sections.append({"distance_km": leg["segment_distance_km"], "speed_limit_kmh": limit})
                source = "module1"
            if not all(math.isfinite(v) and v > 0 for v in (distance, travel_hours)):
                raise ValueError(f"Invalid route geometry for {segment_id}")
            segments.append({
                "id": segment_id, "name": f"TrackSegment_{segment_id}",
                "distance_km": distance, "speed_limit_kmh": speed, "route_source": source,
                "speed_sections": speed_sections,
                "traversing_time_hrs": travel_hours, "safe_headway_hrs": 0.25,
            })
    return segments


def main(passenger_aware=False):
    print("=" * 75)
    print("🚀 FREIGHTOS MODULE 3: OPERATIONAL OPTIMIZATION ON REAL DEMAND")
    print("=" * 75)

    # 1. Pull real forecasted cargos from Module 2
    cargos = fetch_actual_cargos_from_module2()

    # Filter to first 30 pending cargo units to simulate current operational dispatch window
    active_dispatch_cargos = cargos[:30]

    # 2. Provision trains matching the active corridors
    trains = provision_fleet_for_corridors(active_dispatch_cargos)
    segments = build_track_infrastructure(trains)

    # 3. Execute Hybrid Elitist GA + OPT Solver
    print("\n⚙️  Executing Hybrid Elitist GA + OPT Optimization Solver...")
    solver = FreightHeuristicSolverImproved(
        trains=trains,
        cargos=active_dispatch_cargos,
        segments=segments,
        max_iterations=200,
        convergence_patience=20,
    )
    if passenger_aware:
        from Module3.passenger.pipeline import solve_passenger
        results = solve_passenger(trains, active_dispatch_cargos, segments)
        from Module4.adapters import plan_from_solver_result, save_plan
        plan = plan_from_solver_result(results, trains, active_dispatch_cargos, segments)
        save_plan(plan, MODULE3_DIR / "data/passenger/latest_plan.json")
        print("Passenger mode: UNVERIFIED SIMULATION; published-data gaps and synthetic delays are recorded in latest_plan.json")
        print(f"Unscheduled trains: {results['unscheduled_trains']}")
    else:
        results = solver.solve()

    sla = "PASSED" if results["execution_time_seconds"] < 5 else "MISSED"
    print(f"Solver finished in {results['execution_time_seconds']}s (SLA < 5.0s {sla})")
    print(f"📊 Iterations Completed: {results['iterations_completed']} | Best Fitness: {results['best_fitness']}")

    best_sol = results["best_solution"]
    arrivals = results["train_arrivals"]

    print("\n" + "-" * 75)
    print("📋 DISPATCH SCHEDULE & WAGON ALLOCATIONS (REAL DEMAND)")
    print("-" * 75)
    travel = {s["id"]: s["traversing_time_hrs"] for s in segments}
    train_dict = {t["id"]: dict(t, ready_time_hrs=arrivals[t["id"]]-travel[t["segment_id"]])
                  for t in trains if t["id"] in arrivals}
    if passenger_aware:
        for tid, rows in results["resource_schedule"].items():
            train_dict[tid]["ready_time_hrs"] = rows[0]["enter_hrs"]
    active = [tid for tid in best_sol["train_sequence"] if tid in best_sol["allocation"].values()]
    print(f"Loaded trains: {len(active)} | Inactive: {len(trains)-len(active)}")

    allocated_cargo_count = 0
    total_shipped_tonnage = 0.0

    for t_id in active:
        train = train_dict[t_id]
        allocated_cargos = [c_id for c_id, assigned_t in best_sol["allocation"].items() if assigned_t == t_id]
        used_cap = train["max_capacity_tons"] - best_sol["remaining_capacity"][t_id]
        util_pct = (used_cap / train["max_capacity_tons"]) * 100.0

        allocated_cargo_count += len(allocated_cargos)
        total_shipped_tonnage += used_cap

        print(f"\n🚆 Train [{t_id}] ({train['origin']} ➔ {train['destination']})")
        print(f"   • Departure: {train['ready_time_hrs']:.2f} hrs | Arrival: {arrivals[t_id]:.2f} hrs")
        print(f"   • Capacity Loaded: {used_cap:.1f} / {train['max_capacity_tons']} Tons ({util_pct:.1f}%)")
        print(f"   • Allocated Cargos: {len(allocated_cargos)} items {allocated_cargos[:3]}{'...' if len(allocated_cargos) > 3 else ''}")

    print(f"\n📈 Optimization Summary:")
    print(f"   • Cargos Assigned: {allocated_cargo_count} / {len(active_dispatch_cargos)}")
    print(f"   • Total Shipped Volume: {total_shipped_tonnage:.1f} Metric Tons")

    # 4. Virtual Coupling Planner (V2V Platooning)
    print("\n" + "=" * 75)
    print("🔗 VIRTUAL COUPLING CONVOY FORMATION (V2V PLATOONING)")
    print("=" * 75)
    vc_planner = VirtualCouplingPlanner(departure_window_tolerance_hrs=0.5, v2v_dynamic_headway_hrs=0.05)
    convoys = vc_planner.plan_convoys(active, train_dict, arrivals)

    if not convoys:
        print("ℹ️ No platooning opportunities identified within the 30-minute departure window.")
    else:
        for c in convoys:
            print(f"\n⚡ Convoy Platoon: {c['convoy_id']}")
            print(f"   • Leader: {c['leader_train']} | Followers: {c['follower_trains']}")
            print(f"   • Shared Origin: {c['origin_hub']}")
            print(f"   • Headway Gap: {c['headway_compression']}")
            if c["uncoupling_maneuver_required"]:
                print(f"   • ⚠️ Dynamic Uncoupling Scheduled At: {c['uncoupling_location']}")
            else:
                print("   • Common Destination: Main Terminus")

    print("\n" + "=" * 75)
    print("✅ MODULE 3 COMPLETE: Ready for Module 4 Co-Simulation Verification.")
    print("=" * 75)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--passenger-aware", action="store_true")
    main(parser.parse_args().passenger_aware)
