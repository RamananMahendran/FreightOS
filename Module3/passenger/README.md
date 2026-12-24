# Passenger-aware Module 3

This implements the approved first version: existing Chennai corridors, fixed freight paths, GA departure ordering and permitted waiting, a trained ST-GNN, and independent passenger/freight resource checks in Module 4. It is an **unverified synthetic demonstration**, not a dispatch system or a current passenger operating schedule.

The subsequent [Walajabad–Palur unshifted audit](../data/passenger/corridor/README.md) uses an actual read-only PostgreSQL export, excludes siding shortcuts and preserves published passenger times. Its unresolved passenger-input conflicts remain visible; the audit does not silently reconcile them or claim an operational pass.

The separate [Walajabad–Palur synthetic benchmark](../data/passenger/synthetic_wj_palr/README.md) generates bounded feasible passenger timetables from those patterns, trains a corridor-specific ST-GNN, and compares matched GA runs with and without forecast buffers. It preserves the published-data audit.

## Run

From the repository root, using the project's Python environment:

```powershell
python -m Module3.run_module3 --passenger-aware
python -m Module3.passenger.stgnn --epochs 30 --days 30
python -m Module3.passenger.evaluate --iterations 8 --n-cargos 30
python -m pytest Module3/tests/test_passenger.py Module4 Module5/test_module5.py -q
```

The first command saves `Module3/data/passenger/latest_plan.json`. The evaluation saves `evaluation_report.json` and a complete `evaluation_plan.json`, including the frozen resource graph, submitted schedule, forecasts and realized passenger scenario. Load it with `Module4.adapters.load_plan` and POST its JSON as `plan` to `/api/v1/sim/plan` for replay. The evaluation verifies save/load replay equality.

In the dashboard enable **Passenger schedules** in the controls, optionally enable **Use ST-GNN**, then run. The Passenger tab shows forecast status, conflicts, deferred trains and coverage gaps. The API equivalent is POST `/api/v1/sim/run` with `{"passenger_aware":true,"use_stgnn":true,"passenger_seed":7,"n_cargos":30,"observation_cutoff_hrs":0}`. Yard simulation can cause departures to miss submitted slots; these deviations are reported. Passenger-mode simulation does not silently repair the plan with moving-block mitigation.

Runtime dependencies are the existing project dependencies plus PyTorch and NumPy for training/inference. `pdfplumber` is needed only to regenerate the checked-in timetable with `python -m Module3.passenger.import_timetable`. If the model is missing or incompatible, scheduling falls back to known reservations with an explicit status. The included checkpoint was trained on CPU with PyTorch 2.9.1.

Additional dependencies can be installed with `python -m pip install -r Module3/passenger/requirements.txt`. If this workstation's Avast `SSLKEYLOGFILE` named pipe prevents Python HTTP clients from initializing, clear that environment variable for the process; keep certificate verification enabled.

## Data and model boundaries

`data/passenger/timetable.json` contains 556 services extracted from the official Southern Railway suburban timetable effective 14 July 2023; the source PDF is alongside it. The importer records 228 excluded/ambiguous cells. `express_sample.json` adds two independently sourced express examples with their URLs and provenance. They are not an exhaustive or same-edition service manifest. The source files preserve published values; the simulation does not claim these are today's running trains.

The bundled graph maps these to 52 shared section resources. Opposite directions share capacity; conservative junction groups conflict across corridors. Unmapped timings, intermediate interpolation and four boundary station proxies are disclosed. There is no validated physical parallel-track identity. The snapshot has no approved holding sidings, so its freight trains wait at origin. Explicit custom holding resources are supported, reserved and checked (minimum assumed length 700 m).

Because this conservative map merges unknown parallel lines, the published passenger movements conflict within it. A separately labelled scenario generator delays entire passenger itineraries at origin to obtain a capacity-consistent synthetic baseline. Some shifts exceed 93 hours and many services fall outside the 24-hour window. **The demo therefore does not demonstrate non-interference with the original published timetable.** Restoring that claim requires a complete dated service manifest, physical tracks, station dwell/platform and junction occupation data, validated mappings and appropriate operating rules. All these gaps propagate to the UI and Module 5 blocks dispatch approval for incomplete coverage.

The ST-GNN combines neighbor aggregation and a GRU over eight 15-minute observations, predicting resource delay and an upper estimate at 1, 4 and 8 hours. Features include completed observed passage delays, scheduled traffic and time of day. Only observations at or before the cutoff enter inference. Day/scenario splits and normalization fitted only on training data prevent future test labels entering training. Model forecasts add conservative reservation buffers; they never remove known passenger reservations or authorize a conflict. Out-of-horizon reservations retain their timetable clearance without a model buffer.

The 30-day run uses seeds 1–18 for training, 19–24 for validation and 25–30 with a stronger disruption family for forecast testing. Held-out MAE: ST-GNN 10.60 min, timetable 21.98, persistence 11.23, fitted non-graph baseline 9.46. The nominal 90% upper estimate covers only 61.94% of held-out targets, so it is not a calibrated safety bound. Targets are simulated resource delay states, not measured operational passage times. See `training_report.json` for exact metrics and provenance. The paired GA evaluation uses the same budget and seed with/without the model and ordinary-delay held-out seeds; its results do not establish superiority.

## Integration and verification

`contracts.py`, `network.py` and `timetable.py` define the versioned scenario. `scheduler.py` decodes each GA sequence against a frozen reservation snapshot; full, incremental and local-search paths use the same decoder. No feasible slot means unscheduled freight and deferred cargo. Freight paths remain fixed.

`Module4/resource_physics.py` executes submitted section and holding timings using the locomotive model. `resource_validation.py` independently validates route order, timing, permitted holds and resource overlaps against realized passenger movements. It reports conflicts and timing deviations without consulting the ST-GNN. `passenger_telemetry.py` exposes passenger movements for playback. Module 5 rejects incomplete passenger coverage even if a simulator response otherwise says ACCEPT.

Tests cover cross-corridor/opposing/junction conflicts, independent parallel resources, boundary clearance, permitted holds, invalid times, future-observation isolation, checkpoint reload, unscheduled cargo, solver-path consistency, API replay and dispatch rejection. Physical track safety beyond these declared model assumptions remains unverified.
