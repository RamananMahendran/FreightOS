# Walajabad–Palur synthetic benchmark

This is a separate **synthetic research benchmark**, grounded in the actual PostgreSQL `freight_network` export and retrieved passenger patterns. It does not certify compatibility with published passenger operations. The unchanged published-data audit remains in `../corridor/`; its passenger-input conflicts are not repaired or overwritten here.

See [saved results and limitations](RESULTS.md): forecast buffering reduces conflicts but defers more freight, with no ordinary-scenario conflict-free throughput gain and a reduction under severe disruptions.

## Scenario construction

The network uses the 41 audited main-line database edges, totaling 10.235 km. Three contiguous geometry cells provide spatial observations to a graph-convolution/GRU model. All three share one exclusive corridor constraint, in both directions. They are not independent signalling blocks and do not add track capacity. Freight traverses fixed paths, with no invented crossing or holding loops. Freight cell profiles are conservatively stop-to-stop at an assumed 50 km/h cap; clearance is an assumed 2.4 minutes.

The service generator uses all 38 stopping-service patterns and six through-express operating calendars collected for this corridor. Each scenario follows one weekday's service count, directions, time-of-day patterns and observed stopping-service journey-time range. For through expresses, the midpoint of the published bracketing window supplies a synthetic timing preference; sampled stopping-service durations provide an explicitly assumed traversal duration. Exact through times remain unknown. Unresolved special 06902 is excluded and recorded.

Requested departures receive at most three minutes of random jitter. The generator places services sequentially in a 05:00–23:00 window, allowing at most 30 minutes of capacity adjustment from the requested time. It records the original source times, generated times and every adjustment. Services that cannot fit are deferred, never pushed into another day. Passenger timetables are generated independently of freight and frozen before GA runs.

Actual passenger scenarios add correlated entry delays, occasional incidents and slower traversal, while preserving passenger-only resource feasibility. They never consult the freight plan or forecasts. Stress scenarios use longer, stronger incidents. Outcomes crossing midnight would be censored explicitly rather than labeled as on-time; none occurred in the saved run.

## Training and comparison

The saved run contains 72 scenario days: 32 training, eight model-selection validation, eight calibration, 16 ordinary tests and eight stronger-disruption tests. Timetable and delay seeds are recorded per scenario and disjoint across splits. Normalization is fitted only on training data. The ST-GNN and a non-graph GRU comparison each receive 40 training epochs with validation-based checkpoint selection.

Each model input is one hour of five-minute samples: last completed observed clearance delay, known scheduled traffic in the next 30 minutes, and time-of-day sine/cosine. Inference discards passenger outcomes after its observation cutoff. Targets are the maximum positive clearance delay among scheduled passages in the next 30 minutes, two hours and six hours; an empty horizon has target zero. This differs from the earlier whole-network model's target and its scores are not directly comparable.

Separate calibration scenarios supply an optional upward 90th-percentile residual adjustment for future passages. Correlated windows do not provide a formal independent-sample coverage guarantee. Both all-window and active-passage metrics are reported so empty horizons do not conceal poor coverage.

GA comparison uses 24 held-out scenario days, two optimizer seeds and two arms (96 runs). Both arms use identical frozen passenger schedules, realized passenger outcomes, freight demand, population 16 and 16 iterations. Twelve 600-ton cargo jobs compete for fixed-route trains in a four-hour window starting at 08:00 or 16:00. The timetable-only arm uses known reservations; the ST-GNN arm adds its upper-delay buffers to those reservations. Neither arm replans during simulation. Model inference cost is reported separately from optimization time.

The independent Module 4 verifier checks every generated passenger baseline and realized scenario, the submitted freight constraints, and actual freight/passenger conflicts. Future passenger outcomes are attached to the plan only after optimization. Conflicting freight cargo is excluded from the reported conflict-free shipped tonnage; nominal planned tonnage is also reported. Paired bootstrap intervals resample scenario days, averaging the two GA seeds within each day.

## Reproduce and inspect

From the repository root:

```powershell
python -m Module3.passenger.synthetic_training --epochs 40
python -m Module3.passenger.synthetic_evaluation --iterations 16
python -m Module3.passenger.synthetic_results
python -m pytest Module3/tests/test_synthetic_corridor.py Module3/tests/test_corridor.py Module3/tests/test_passenger.py -q
```

These commands read the archived database and timetable evidence, so no live database connection or network download is required to reproduce the experiment. An absent/incompatible input or model causes an explicit error; the benchmark does not silently substitute a fallback network or model. Refreshing the original sources requires re-auditing them first.

Artifacts:

- `network.json`: actual main-line provenance, spatial cells and adjacency.
- `example_timetable.json`: source-to-synthetic timing changes for one day.
- `scenarios.json`: every frozen timetable, delay seed, realized passenger movement and deferred service.
- `stgnn.pt`, `non_graph_gru.pt`: separately trained corridor checkpoints.
- `training_report.json`: splits, calibration, ordinary/stress forecast scores and runtime versions.
- `evaluation_report.json`: matched GA results, paired intervals and published-audit integrity hashes.
- `example_timetable_plan.json`, `example_stgnn_plan.json`: replayable plans for the same held-out case.
- `example_*_verification.json`: independent simulator checks for those plans.

POST an example plan as the `plan` field to `/api/v1/sim/plan` with `simulate_yard: false` to replay it. The existing application continues to label coverage incomplete and cannot approve operational dispatch. The prior dashboard demo is not silently replaced by this benchmark.
