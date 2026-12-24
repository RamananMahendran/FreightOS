# FreightOS Module 3 | Fair benchmarking and optimizer handoff

## Decision and evidence

The research question is whether the hybrid reaches a validated solution within one service point of CBC's reference at least three times faster. A proven optimum can only be matched. Five-second incumbent comparisons and time-to-quality comparisons answer different questions. Only locked hard-policy evaluation can support the primary claim.

The previous 30-request run took 32 ms for the hybrid and 456 ms for CBC. The hybrid loaded three trains below 60%, while CBC enforced that minimum and used none. Removing the CBC floor yielded 35 ms but still left different objectives. Retain these results only as diagnostics. The historical scaler reassigned OD pairs, recycled demand, clipped differences and used a denominator of one for zero objectives. Its zero-gap claims are withdrawn.

Module 2 generates synthetic corridor/commodity daily tonnes. The 1,200 base is multiplied by commodity share and 0.02 regional share, trend, seasonality, calendar, noise and disruptions. The forecast export rounds daily predictions in tonnes to two decimals. A row is a daily aggregate treated as an indivisible request by Module 3. It is not an observed wagon manifest. The available 14 days contain 112 rows across eight OD pairs, 645.91 t in total and at most 185.47 t on one corridor. Even a 2,400 t rake requires 1,440 t. Preserve the source forecast. Recalibrate production only with independent corridor tonnage and shipment data.

## Implementation map

1. Module3/optimization/problem.py defines immutable cargo, train, problem and plan tuples. Array positions serve as unique IDs. Check each proposal against original input weights, compatible OD, unique assignment, activation, capacity, readiness, release, entry headway, precedence, horizon and full objective within 1e-6. Module 4 retains detailed physics and safety checks.
2. The five-second comparison uses the same greedy construction and route snapshot. Both solvers allow cancellations and pending cargo. Hard policy requires 60–100% active load. Soft policy adds half the sum of positive fractional shortfalls below 60%. Only loaded trains occupy resources. Minimize J = (pending priority + priority-weighted hours late / 48) / (2 × total priority), plus any soft penalty. Zero demand costs zero. Report Q = 100(1 − J), with no clipping.
3. Module3/optimization/cbc.py builds a sparse PuLP model with compatibility filtering, time bounds, activated ordering, optional waiting, interchangeable-train symmetry and slack variables. Serial CBC reads a common starting plan. A subprocess watchdog bounds search. Check start_read, start_used, solution status, termination line and lower bound. CBC minimizes a scaled objective without the constant, so translate bounds before comparing. A feasible time limit is not a certificate. Keep the historical MILP and simplified GAMS example out of primary results.
4. Module3/optimization/search.py implements B0 greedy, B2 matched legacy evolution with independent rescoring, M1 diverse repaired GA, M2 train-group crossover with release ordering, swap moves and cached per-train scoring, and M3 adaptive destruction/reinsertion. B1 is CBC. The decoder fills compatible bins, moves surplus, closes underfilled trains and rebuilds a schedule. Cache keys cover the train's cargo group and all predecessor resource limits. The initial incumbent is always available. Search uses 40 individuals, 250 generations, four elites, four-way tournaments, adaptive mutation and patience 20. ALNS uses five removal and four insertion strategies, 10–25% removal, three trials every fifth generation or after eight stagnant generations, and credit updates every ten. The five-second run reserves 0.2 seconds for return and validation.
5. The operational CLI retains the current production solver. It reports scheduled departures and filters empty trains from convoy planning. Benchmark schedules use ordered segment entries and indexed assignments. Before production adoption, map indices to operational IDs, expose intermediate waits to the twin, validate on Module 4, then explicitly select a deployment policy. Do not silently replace production with the benchmark policy.

## Frozen experiments

See [execution instructions](Module3/benchmarks/README.md). The complete serial driver is `python -B -m Module3.benchmarks.campaign`. It resumes completed trials, checks the two largest congested development cases first, then runs both development policies. It stops on invalid records or source changes. Require M3 to improve mean hard development J against B2 before recording selection and entering evaluation. This automated gate is an implementation choice. Review memory and timeout logs before interpreting results.

| Fleet | Requests | OD pairs |
|---:|---:|---:|
| 4 | 20 | 2 |
| 10 | 80 | 3 |
| 20 | 200 | 4 |
| 40 | 500 | 6 |
| 80 | 1,200 | 8 |
| 120 | 2,400 | 8 |

Cross each scale with 75%, 100% and 125% demand per corridor, normal and congested timing, and seeds 1000–1009. Seeds 1000–1002 produce 108 development cases, 1003–1009 produce 252 held-out cases. The pilot uses one balanced congested development case per scale through 40. Keep the 112-row forecast separate. Synthetic lognormal weights are normalized to centitonnes and resampled for fit. The generator samples forecast priorities by OD. Shared stretches are inferred from consecutive snapshot edges, durations from route distance at an assumed 80 km/h. Congested routes use a synthetic second-half resource per corridor pair. Ready/release times span 0–12 hours. Slack above earliest arrival spans 4–12 hours or 0.25–3 hours. Synthetic horizon is 48 hours. The forecast uses 336 hours.

Run GA seeds 2000–2009 and three CBC timing replicates per evaluation case. Use the same machine, one solver at a time, randomized order, identical timing boundaries and independent validation. The 60-second CBC reference extends to 300 seconds for unresolved cases through 20 trains. Compare against a proven optimum where possible. Otherwise report signed loss 100(Jga − Jref) and uncertainty 100(Jga − lower bound). Investigate any material improvement on a proven optimum. Do not use a greedy fallback as the reference.

Use independent checkpoints of 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 10, 15, 30 and 60 seconds. Stop a replicate at the first validated, in-budget J ≤ Jref + 0.01. Count an already adequate common greedy solution as a tie. Report censoring. A conservative checkpoint ratio divides the preceding failed CBC budget by the successful GA budget. This is a grid estimate, not a continuous trace. Report observed five-second scores separately.

## Acceptance and handoff

### Measured pilot on 18 December 2026

The final pilot and forecast checks produced 60 valid outputs. All eight synthetic CBC runs read and used their MIP start and stopped at the solver time limit. At the five-second operational budget, M3 tied B1 once and improved the service score three times under the hard rule.

| Trains | CBC seconds | Hybrid seconds | CBC score | Hybrid score |
|---:|---:|---:|---:|---:|
| 4 | 4.591 | 0.050 | 94.12 | 94.12 |
| 10 | 4.588 | 0.391 | 96.03 | 97.57 |
| 20 | 4.514 | 0.682 | 95.11 | 97.63 |
| 40 | 4.158 | 4.505 | 93.83 | 98.10 |

One development seed per scale, 100% demand and synthetic congestion. These runtimes measure return of the final plan within the operational budget. They do not measure when CBC first crossed the quality threshold. M2 sometimes exceeded M3, so the benefit of ALNS remains open. The original forecast produced optimal empty schedules under both policies.

The pilot consumed about 74 seconds of measured dispatch time. The full serial experiment may take days. Just exhausting 720 reference budgets of 60 seconds would take 12 hours, before extended references, checkpoints, repetitions or report generation. Monitor output/module3_benchmark/campaign_run.log and campaign_run_errors.log. Resume only if the process has stopped.

The primary group contains 168 hard-policy cases with 20–120 trains. Require 100% valid responses, P95 below five seconds, at least 95% reference coverage, 95% median GA target attainment, and 90% paired timing coverage. Require the lower 95% confidence limit on geometric mean conservative speedup to reach 3× both for paired observations and after assigning unresolved pairs 1×. Use 10,000 stratified bootstrap samples over instances. Report paired Wilcoxon tests with Holm adjustment as supplementary evidence. Keep tiny and small results for exactness checks, and soft results separate. Report all losses, missing references, overruns, timeouts and failures.

Inspect output/module3_benchmark/benchmark_report.md, summary.csv, summary.json, pairs files, solver_logs and figures. The 12 plot families cover runtime, comparable speed, quality loss, checkpoints, cargo, tardiness, utilization, runtime spread, heatmap, ablations, tradeoffs and policy. Only render evidence that exists. No superiority statement is justified by pilot data.

Run correctness tests before resuming experiments. Include enumeration on small instances, boundary loads, route and headway violations, timeouts, reproducibility, cached versus full scoring, forecast ingestion and Module 4 calibration. Preserve old cohorts and freeze new configuration hashes before evaluation. Never tune on held-out cases.

Optional follow-up M4 can fix assignments outside five trains and 30 requests and spend at most 0.25 s inside the same five-second budget on MILP neighborhood repair. Retain M3 unless a new development comparison justifies the cost. Geographic expansion is gated on Chennai validation. Verify regional boundaries, topology, stable station and track IDs, calibrated demand and longer planning horizons before a separately frozen Southern Railway study. Do not extrapolate synthetic Chennai results to regional operations.
