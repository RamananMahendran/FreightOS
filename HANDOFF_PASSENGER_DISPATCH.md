# FreightOS handoff — passenger-aware corridor simulation

## Current user goal
Investigate why a passenger headway conflict appears, then implement a hold-and-revalidate dispatcher so freight waits safely or is deferred. Show those waits and deferrals in simulation. This work was authorized but has NOT yet been implemented. The user then requested this compact handoff.

## Workspace and constraints
- Repository: C:\Users\raman\Documents\FreightOS; PowerShell; Python 3.13, CPU PyTorch.
- Preserve existing modified/untracked files. Do not reset the working tree.
- No commits or deployment requested. No additional permission needed for authorized implementation/testing.
- Do not spawn subagents unless explicitly requested.
- SSLKEYLOGFILE inherited from Avast can break HTTP clients; clear only in the command process when necessary: $env:SSLKEYLOGFILE=''.
- PostgreSQL was accessible in earlier work via Module1/.env; never expose credentials. Current benchmark reproduces from an archived actual AGE network export, not a live database fetch.

## Decisions already agreed
- Start with existing Chennai corridors; fixed freight paths, optimize departures and permitted waits.
- Synthetic passenger timetables grounded in actual network and published passenger patterns, with simulated movement histories for training.
- Clearly labeled unverified demo permitted when coverage is incomplete.
- Keep published-data audit separate and unchanged; synthetic adjustments must never be represented as published times.
- ST-GNN informs GA; independent simulation verifies passenger conflicts.

## Implemented
1. Walajabad–Palur synthetic benchmark plus two actual geometric subsections: Walajabad–Palayasivaram and Palayasivaram–Palur.
2. Separate 72-day datasets and 40-epoch ST-GNN/non-graph GRU checkpoints for all three. Additional-section timings are projected synthetic patterns, not published intermediate times.
3. Dashboard corridor/scenario selector, ST-GNN toggle, matched GA comparisons, buttons replaying either arm.
4. Frozen resource geometry drives map playback in both directions; no fabricated entry siding. Purple passenger trains, modeled conflict highlighting, comparison of conflicted trains, events, deferred freight, planned/conflict-free tons and waiting.
5. Registry/custom input packs support additional continuous fixed linear corridors; foreign checkpoint network fingerprints rejected. Branching routes and certified station-track assignments are not implemented.
6. REST stored replay and WebSocket benchmark metadata/error recovery.

## Important files
- Module3/data/passenger/BENCHMARK_DASHBOARD.md — usage and corridor onboarding guide.
- Module3/data/passenger/benchmark_corridors.json — three configured corridor definitions.
- Module3/passenger/registry.py — catalog, geometry subsections, custom packs.
- Module3/passenger/synthetic_corridor.py — frozen synthetic schedules and exogenous realized delays.
- Module3/passenger/synthetic_training.py — training/prediction, --corridor ID.
- Module3/passenger/synthetic_evaluation.py — matched GA arms, workload and independent validation, --corridor ID.
- Module3/passenger/synthetic_results.py — existing Walajabad–Palur aggregate results rendering; not generalized to all corridors.
- Module3/optimizer.py and Module3/passenger/scheduler.py — passenger reservations and GA decoding; inspect before changes.
- Module4/benchmark.py — cached matched plans, fixed optimizer seed 73/population 16/iterations 16.
- Module4/api.py — benchmark request routing, simulation and WebSocket stream.
- Module4/resource_validation.py, resource_physics.py — independent resource/physics validation.
- Module4/resource_geo.py — continuous route geometry and station mapping.
- Module4/telemetry.py, passenger_telemetry.py — freight/passenger playback, trips and events.
- frontend/src/App.jsx, components/ControlDrawer.jsx, BenchmarkPanel.jsx, MapCanvas.jsx, PassengerPanel.jsx.
- Module4/test_benchmark_dashboard.py — eight tests, including all corridor replay, comparison, WebSocket recovery, custom directions and missing/foreign models.

## Data and evidence
- Published audit: Module3/data/passenger/corridor/. Includes live_network.json (11,836 nodes/12,295 edges), source manifest and timetable evidence. Audit remains incomplete/rejected; four weekday opposing overlaps, unresolved service 06902, six through-express timing envelopes.
- Mainline geometry: OSM way 24161894, 41 edges, about 10.235 km; three siding ways excluded. Three observation cells retain one exclusive conflict group, not invented signaling capacity.
- WJ: OSM_NODE_261716087; PALR: OSM_NODE_3725756379; PYV: OSM_NODE_2048191334.
- Artifacts: synthetic_wj_palr/, synthetic_wj_pyv/, synthetic_pyv_palr/ under Module3/data/passenger/.
- Each dataset: 32 training, 8 validation, 8 calibration, 16 ordinary tests, 8 stress tests. Dashboard only allows held-out scenarios 48–71.
- Existing WJ–PALR aggregate: 96 runs (24 days × two GA seeds × two modes). Ordinary mean conflicted freight reduced 2.66 to 0.28 but conflict-free tonnage unchanged (~2831 t); stress tonnage decreased 2850 to 2625 t, with more deferrals. Do not claim ST-GNN guarantees safety or improves throughput.

## Why the user sees conflicts: hypothesis to verify
GA plans against known timetable reservations; ST-GNN adds predicted delay buffers. Exogenous realized passenger delays reach independent simulation after optimization. Buffers can underestimate those delays, so a timetable-feasible plan can still conflict during replay. Existing benchmark deliberately reports these conflicts; it has no automatic safe dispatch repair.
This explanation has NOT been confirmed against the user's particular run. First reproduce the default held-out scenario and inspect report events/resource IDs/times. Distinguish a known-reservation violation (bug) from a realized-delay conflict. Existing safety coverage remains incomplete regardless of a zero-conflict simulation result.

## Next implementation: hold and revalidate
1. Trace benchmark/API/simulator path and reproduce exact passenger headway event. Compare planned reservations, forecast buffers, realized movement intervals and freight occupancy/clearance.
2. Add a deterministic execution dispatcher, separate from GA and forecast logic. Before freight enters a shared resource, validate its full safe occupancy including clearance against passenger occupancy and other released freight.
3. Hold at origin or explicitly permitted holding resources only. Never invent a siding or stop freight inside an unsafe occupied section. Respect the exclusive corridor conflict group spanning observation cells.
4. Revalidate after a hold; propagate changed times through the complete freight traversal. Defer freight if no safe release fits the horizon. Record reasons, affected resource/passenger, requested/released times and deferred cargo.
5. Avoid future-information leakage into the GA/model. If execution uses full realized passenger trajectories to find safe releases, explicitly label this as a simulation oracle; prefer a clearly defined observable occupancy/release model for a realistic dispatcher. Define this choice before coding.
6. Independently verify the executed schedule after dispatch; fail closed on residual overlaps or missing required mappings. Do not convert incomplete-coverage plans to operational approval.
7. Show origin/permitted holds on the map/timeline; deferred freight must not appear moving. Add explicit held/deferred counts and reasons to dashboard; distinguish planned GA output from executed outcomes.
8. Apply the same dispatcher policy to both comparison arms so comparisons remain fair. Preserve raw planning conflict metrics where useful, separately label execution conflicts, waits, deferrals and throughput.
9. Test opposing and same-direction traffic, clearance margins, delayed passengers, freight–freight conflicts, multiple cells sharing a conflict group, no available slot/horizon overflow, and permitted holding constraints. Check both map directions, monotonic timestamps, REST and WebSocket replay consistency.

## Verification already completed
- 124 Module4/Module5 regression tests passed (about 20 minutes).
- 27 focused passenger/corridor/dashboard tests passed.
- After final provenance edits, eight dashboard tests passed again.
- Frontend Vite production build passed; normal large-chunk warning.
- git diff --check had no substantive errors.
- Logs: tmp/passenger/dashboard-full-tests.log, dashboard-final-tests.log, dashboard-last-tests.log, dashboard-build.log.
- Browser visual verification incomplete: in-app browser could not access localhost; later HTTP probe also timed out. Do not claim visual validation passed. Uvicorn session 63461 later exited; Vite session 90795 may still run. Check processes/ports before starting new servers; do not terminate unrelated user processes.

## Useful commands
python -m pytest Module4/test_benchmark_dashboard.py Module3/tests/test_synthetic_corridor.py Module3/tests/test_corridor.py Module3/tests/test_passenger.py -q
python -m uvicorn Module4.api:app --port 8004
# frontend directory:
npm run dev
# train/evaluate a configured corridor:
python -m Module3.passenger.synthetic_training --corridor palayasivaram_palur --epochs 40
python -m Module3.passenger.synthetic_evaluation --corridor palayasivaram_palur --iterations 16

## Suggested next-agent opening
Read this handoff and applicable repository instructions, inspect the current diff and dispatcher/validation code, reproduce a benchmark conflict, then implement and test safe execution holds and deferrals. Do not repeat already completed model training or rewrite the published audit.
