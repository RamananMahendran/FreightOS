# Synthetic benchmark results

ST-GNN buffering reduced modeled freight conflicts by scheduling fewer trains. It did not improve conflict-free shipped tonnage in this experiment. These results apply to the declared synthetic generator, not operational passenger traffic.

| Scenario family / metric (mean per run) | Timetable GA | ST-GNN GA |
| --- | ---: | ---: |
| Ordinary: freight trains with conflicts | 2.656 | 0.281 |
| Ordinary: planned cargo, tons | 4425.000 | 3000.000 |
| Ordinary: conflict-free cargo, tons | 2831.250 | 2831.250 |
| Ordinary: deferred freight trains | 4.625 | 7.000 |
| Ordinary: fraction of fully conflict-free runs | 0.000 | 0.719 |
| Severe disruption: freight trains with conflicts | 2.750 | 0.625 |
| Severe disruption: planned cargo, tons | 4500.000 | 3000.000 |
| Severe disruption: conflict-free cargo, tons | 2850.000 | 2625.000 |
| Severe disruption: deferred freight trains | 4.500 | 7.000 |
| Severe disruption: fraction of fully conflict-free runs | 0.000 | 0.375 |

The ordinary test comprises 16 independent scenario days with two GA seeds per day; the severe test comprises eight days with two seeds. Both arms use population 16 and 16 iterations. All 72 generated passenger baselines and realized passenger scenarios passed independent resource checks. All 96 submitted freight schedules passed their known-reservation checks; conflicts above arise against independently realized passenger delays.

Conflict-free cargo excludes any cargo assigned to a freight train involved in a modeled conflict. This is not a recommendation to dispatch any portion of a rejected plan. Lower waiting totals partly reflect deferred trains and must not be interpreted as a throughput improvement.

## Paired throughput uncertainty

- Ordinary: ST-GNN minus timetable mean = 0.0 tons; paired day bootstrap 95% interval [-206.2, 150.0] tons.
- Severe disruption: ST-GNN minus timetable mean = -225.0 tons; paired day bootstrap 95% interval [-412.5, -75.0] tons.

## Forecast quality

| Held-out family | ST-GNN MAE | Persistence MAE | Non-graph GRU MAE | Upper coverage on upcoming passages |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 2.04 min | 5.38 min | 2.08 min | 88.6% |
| Severe disruption | 5.77 min | 10.81 min | 5.79 min | 62.4% |

The graph model only narrowly outperformed the non-graph GRU in point error. This experiment does not establish that spatial aggregation itself causes the GA improvement: the main comparison adds learned uncertainty buffers to an unbuffered timetable baseline. A matched static-buffer or non-graph-buffer scheduling ablation is needed to isolate that contribution.

Upper estimates are undercovered under severe disruptions. Replanning and further robustness experiments remain necessary; the saved results were not used to retune this checkpoint.

## Verification

25 focused tests passed, including bounded/reproducible generation, shared-track exclusion, future-outcome isolation, checkpoint compatibility, split separation, identical GA budgets, replay and dispatch rejection. Published-audit hashes remained unchanged during evaluation.

![Matched scheduling comparison](comparison.png)

Exact values, paired intervals and every run are in `evaluation_report.json`; model metrics and seeds are in `training_report.json`.
