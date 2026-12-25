# Synthetic corridor simulation

Start Module 4 (`python -m uvicorn Module4.api:app --port 8004`) and the frontend (`npm run dev` in `frontend`). In Simulation Controls choose a corridor, select an ordinary or severe-disruption held-out scenario, set the ST-GNN toggle, and click **Run & compare**. The Compare tab shows both scheduling arms; its replay buttons switch the map to either plan. Passenger trains are purple; modeled conflicts are red. Deferred freight does not move on the map.

Both arms use identical passenger timetables, realized delays, freight demand, fixed paths and optimizer budget. GA optimizes departure times and permitted waits. The independent simulator checks realized conflicts. Comparison reports freight trains with conflicts, conflict events, deferred freight, planned cargo, conflict-free cargo and mean scheduled wait. Conflict-free cargo excludes all cargo on a conflicted freight train. Each dashboard comparison is one scenario with GA seed 73, population 16 and 16 iterations, not the aggregate research result.

## Available corridors

| ID | Geometry and passenger basis |
|---|---|
| `walajabad_palur` | Archived PostgreSQL/AGE mainline geometry; published endpoint service patterns used to synthesize timetables |
| `walajabad_palayasivaram` | Actual subsection of that mainline; projected synthetic patterns, not published intermediate timings |
| `palayasivaram_palur` | Actual subsection of that mainline; projected synthetic patterns, not published intermediate timings |

All three have separate 72-day datasets and separately trained 40-epoch ST-GNN and non-graph GRU checkpoints. The two added sections have dashboard paired-run validation; the existing 96-run aggregate report belongs to Walajabad–Palur only. Training and evaluation accept `--corridor ID`:

```powershell
python -m Module3.passenger.synthetic_training --corridor palayasivaram_palur --epochs 40
python -m Module3.passenger.synthetic_evaluation --corridor palayasivaram_palur --iterations 16
```

The published-data audit in `corridor/` remains separate and unchanged. Timetable adjustments are confined to the explicitly synthetic datasets. Reproduction uses the archived database export, not a new live database query. These experiments do not certify dispatch safety: missing signaling, station routes, holding loops and unresolved services remain visible coverage gaps.

## Add another corridor

Add an entry to `benchmark_corridors.json` with unique `id`, `name`, `origin`, `destination`, `origin_name`, `destination_name`, a simple `artifact_directory` basename, descriptive `pattern_basis`, and `input_network: true`. Put these two inputs in that artifact directory:

- `input_network.json`: `resources` (the Resource schema from `Module3/passenger/contracts.py`), square nonnegative `adjacency` with nonempty rows, and `provenance` documenting actual network source and mapping assumptions. Resource paths use `[longitude, latitude]`; resources must form one continuous ordered positive-length route. Preserve exclusive conflict groups and real clearance assumptions. Observation cells must not invent additional track capacity.
- `input_patterns.json`: `services`, `nonstop_envelopes`, `unresolved_inventory_services`, optionally `minimum_duration_minutes`. Each service includes `train_id`, `source_url`, `origin`, explicit `direction` (+1 along resource order, -1 reverse), `depart_hrs`, `arrive_hrs`, `weekdays` (Monday=0), and `timing_basis` (`published_endpoint_times` for endpoint observations). Nonstop envelopes bound passage rather than claim precise passage times. Supply at least one stopping-service duration pattern.

Run training and evaluation for the new ID, inspect source mapping and both-direction replay, then refresh the dashboard. No frontend changes are required. The selector lists prepared datasets; ST-GNN requires that corridor's checkpoint and rejects a foreign network fingerprint. Missing checkpoints are not substituted. Timetable-only operation remains available for prepared packs without a model.

The reusable framework currently supports fixed linear routes in both directions. Branching networks, multiple alternative paths, and certified station/track assignment require additional routing and resource mapping work; adding a registry entry alone does not implement those capabilities.

## Verification

```powershell
python -m pytest Module4/test_benchmark_dashboard.py Module3/tests/test_synthetic_corridor.py Module3/tests/test_corridor.py Module3/tests/test_passenger.py -q
```

The dashboard tests cover all three corridors, geometry bounds and reversed endpoints, passenger playback, matched comparisons, stored replay, WebSocket selection and error recovery, custom direction handling, and missing/foreign checkpoint rejection.
