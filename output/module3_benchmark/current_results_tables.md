# Completed development cases

Hard 60% policy, fixed 5-second budget. One seeded run per solver and instance. 74 valid solver records across 13 distinct development cases.

| Trains | Cases | Greedy | CBC | Legacy GA | GA + repair | GA + search | GA + ALNS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 11/18 | 0.0280 | 0.0130 | 0.0102 | 0.0148 | 0.0101 | 0.0101 |
| 80 | 1/18 | 0.0591 | 0.0591 | 0.0347 | 0.0555 | 0.0172 | 0.0155 |
| 120 | 1/18 | 0.0740 | 0.0740 | 0.0500 | 0.0683 | 0.0199 | 0.0193 |

Values are median objective J, lower is better. A dash means that solver has no completed measurement for the listed scale. CBC time-limit incumbents are included as feasible solutions. These are development results, not held-out evidence.

## Median validated dispatch time (seconds)

| Trains | Cases | Greedy | CBC | Legacy GA | GA + repair | GA + search | GA + ALNS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 11/18 | 0.000 | 0.387 | 0.165 | 0.066 | 0.053 | 0.045 |
| 80 | 1/18 | 0.007 | 4.866 | 4.802 | 1.159 | 2.806 | 4.801 |
| 120 | 1/18 | 0.015 | 4.872 | 4.803 | 2.710 | 4.811 | 4.815 |

Times include plan construction and independent validation. Median over completed runs. A five-second budget does not measure time to comparable quality.

## Figure captions

**Figure 1. Development quality and runtime.** Synthetic Chennai instances, hard minimum utilization of 60%, fixed five-second solver budgets. Left panel reports median objective by train count. Right panel reports validated runtime distribution across completed runs. The subtitle reports represented cases. Missing runs and unprocessed workloads are not imputed. CBC time-limit results are incumbents.

## Stopped workload

The resumable campaign was stopped after user direction. It had reached the 4-train, 100%-demand, normal-traffic development cases and the isolated 80- and 120-train pilot cases. Development includes 108 cases, so this snapshot is incomplete. The full time-to-quality experiment did not complete.
