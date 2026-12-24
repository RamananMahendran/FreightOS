# Module 3 | Chennai benchmark

Pilot, development and evaluation use synthetic shipments. Forecast uses the original Module 2 weights.
Times include model construction and validation. A cutoff may return the common greedy fallback.
The five-second comparison below includes valid returned schedules, including fallbacks.


## development / hard
97 trials, 0 errors, 7 overruns.

| Solver | Fleet | Runs | Median seconds | P95 seconds | Median J | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 4 | 11 | 0.0002 | 0.0006 | 0.02799 | 0 |
| B0 | 80 | 1 | 0.0070 | 0.0070 | 0.05908 | 0 |
| B0 | 120 | 1 | 0.0153 | 0.0153 | 0.07404 | 0 |
| B1 | 4 | 11 | 0.3873 | 4.7322 | 0.01301 | 1 |
| B1 | 80 | 1 | 4.8659 | 4.8659 | 0.05908 | 1 |
| B1 | 120 | 1 | 4.8723 | 4.8723 | 0.07404 | 1 |
| B2 | 4 | 10 | 0.1648 | 0.4287 | 0.01019 | 0 |
| B2 | 80 | 1 | 4.8023 | 4.8023 | 0.03468 | 0 |
| B2 | 120 | 1 | 4.8032 | 4.8032 | 0.05003 | 0 |
| M1 | 4 | 10 | 0.0661 | 0.2976 | 0.01481 | 0 |
| M1 | 80 | 1 | 1.1590 | 1.1590 | 0.05555 | 0 |
| M1 | 120 | 1 | 2.7102 | 2.7102 | 0.06828 | 0 |
| M2 | 4 | 10 | 0.0529 | 0.2071 | 0.01005 | 0 |
| M2 | 80 | 1 | 2.8062 | 2.8062 | 0.01722 | 0 |
| M2 | 120 | 1 | 4.8113 | 4.8113 | 0.01994 | 0 |
| M3 | 4 | 10 | 0.0453 | 0.1693 | 0.01013 | 0 |
| M3 | 80 | 1 | 4.8011 | 4.8011 | 0.01549 | 0 |
| M3 | 120 | 1 | 4.8146 | 4.8146 | 0.01930 | 0 |

M3 vs B0 wins / ties / losses: 12 / 0 / 0

M3 vs B1 wins / ties / losses: 3 / 7 / 2

M3 vs B2 wins / ties / losses: 7 / 4 / 1

M3 vs M1 wins / ties / losses: 5 / 6 / 1

M3 vs M2 wins / ties / losses: 2 / 9 / 1

Paired Wilcoxon vs B0, Holm p = 0.0024414

Paired Wilcoxon vs B2, Holm p = 0.0625

Paired Wilcoxon vs M1, Holm p = 0.1875

Paired Wilcoxon vs B1, Holm p = 0.625

Paired Wilcoxon vs M2, Holm p = 0.625

## forecast / hard
6 trials, 0 errors, 0 overruns.

| Solver | Fleet | Runs | Median seconds | P95 seconds | Median J | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 16 | 1 | 0.0003 | 0.0003 | 0.50000 | 1 |
| B1 | 16 | 1 | 0.1066 | 0.1066 | 0.50000 | 0 |
| B2 | 16 | 1 | 0.1353 | 0.1353 | 0.50000 | 1 |
| M1 | 16 | 1 | 0.0768 | 0.0768 | 0.50000 | 1 |
| M2 | 16 | 1 | 0.0800 | 0.0800 | 0.50000 | 1 |
| M3 | 16 | 1 | 0.0792 | 0.0792 | 0.50000 | 1 |

M3 vs B0 wins / ties / losses: 0 / 1 / 0

M3 vs B1 wins / ties / losses: 0 / 1 / 0

M3 vs B2 wins / ties / losses: 0 / 1 / 0

M3 vs M1 wins / ties / losses: 0 / 1 / 0

M3 vs M2 wins / ties / losses: 0 / 1 / 0

## forecast / soft
6 trials, 0 errors, 0 overruns.

| Solver | Fleet | Runs | Median seconds | P95 seconds | Median J | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 16 | 1 | 0.0003 | 0.0003 | 0.50000 | 1 |
| B1 | 16 | 1 | 0.1246 | 0.1246 | 0.50000 | 0 |
| B2 | 16 | 1 | 0.2063 | 0.2063 | 0.50000 | 1 |
| M1 | 16 | 1 | 0.1031 | 0.1031 | 0.50000 | 1 |
| M2 | 16 | 1 | 0.1023 | 0.1023 | 0.50000 | 1 |
| M3 | 16 | 1 | 0.1023 | 0.1023 | 0.50000 | 1 |

M3 vs B0 wins / ties / losses: 0 / 1 / 0

M3 vs B1 wins / ties / losses: 0 / 1 / 0

M3 vs B2 wins / ties / losses: 0 / 1 / 0

M3 vs M1 wins / ties / losses: 0 / 1 / 0

M3 vs M2 wins / ties / losses: 0 / 1 / 0

## pilot / hard
24 trials, 0 errors, 0 overruns.

| Solver | Fleet | Runs | Median seconds | P95 seconds | Median J | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 4 | 1 | 0.0002 | 0.0002 | 0.06367 | 0 |
| B0 | 10 | 1 | 0.0004 | 0.0004 | 0.04019 | 0 |
| B0 | 20 | 1 | 0.0009 | 0.0009 | 0.04888 | 0 |
| B0 | 40 | 1 | 0.0019 | 0.0019 | 0.06173 | 0 |
| B1 | 4 | 1 | 4.5910 | 4.5910 | 0.05880 | 0 |
| B1 | 10 | 1 | 4.5880 | 4.5880 | 0.03970 | 0 |
| B1 | 20 | 1 | 4.5144 | 4.5144 | 0.04888 | 0 |
| B1 | 40 | 1 | 4.1575 | 4.1575 | 0.06173 | 0 |
| B2 | 4 | 1 | 0.0997 | 0.0997 | 0.06367 | 0 |
| B2 | 10 | 1 | 0.1917 | 0.1917 | 0.02591 | 0 |
| B2 | 20 | 1 | 1.4383 | 1.4383 | 0.02629 | 0 |
| B2 | 40 | 1 | 4.5705 | 4.5705 | 0.02161 | 0 |
| M1 | 4 | 1 | 0.0679 | 0.0679 | 0.05915 | 0 |
| M1 | 10 | 1 | 0.0755 | 0.0755 | 0.03719 | 0 |
| M1 | 20 | 1 | 0.1667 | 0.1667 | 0.04106 | 0 |
| M1 | 40 | 1 | 0.4231 | 0.4231 | 0.04931 | 0 |
| M2 | 4 | 1 | 0.0697 | 0.0697 | 0.05880 | 0 |
| M2 | 10 | 1 | 0.4678 | 0.4678 | 0.02368 | 0 |
| M2 | 20 | 1 | 1.7485 | 1.7485 | 0.02212 | 0 |
| M2 | 40 | 1 | 4.3584 | 4.3584 | 0.01908 | 0 |
| M3 | 4 | 1 | 0.0503 | 0.0503 | 0.05880 | 0 |
| M3 | 10 | 1 | 0.3908 | 0.3908 | 0.02432 | 0 |
| M3 | 20 | 1 | 0.6821 | 0.6821 | 0.02366 | 0 |
| M3 | 40 | 1 | 4.5051 | 4.5051 | 0.01899 | 0 |

M3 vs B0 wins / ties / losses: 4 / 0 / 0

M3 vs B1 wins / ties / losses: 3 / 1 / 0

M3 vs B2 wins / ties / losses: 4 / 0 / 0

M3 vs M1 wins / ties / losses: 4 / 0 / 0

M3 vs M2 wins / ties / losses: 1 / 1 / 2

## pilot / soft
24 trials, 0 errors, 0 overruns.

| Solver | Fleet | Runs | Median seconds | P95 seconds | Median J | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 4 | 1 | 0.0002 | 0.0002 | 0.06367 | 0 |
| B0 | 10 | 1 | 0.0005 | 0.0005 | 0.04019 | 0 |
| B0 | 20 | 1 | 0.0008 | 0.0008 | 0.04888 | 0 |
| B0 | 40 | 1 | 0.0026 | 0.0026 | 0.06173 | 0 |
| B1 | 4 | 1 | 4.6010 | 4.6010 | 0.05880 | 0 |
| B1 | 10 | 1 | 4.5965 | 4.5965 | 0.04019 | 0 |
| B1 | 20 | 1 | 4.5166 | 4.5166 | 0.04888 | 0 |
| B1 | 40 | 1 | 4.2458 | 4.2458 | 0.06173 | 0 |
| B2 | 4 | 1 | 0.0965 | 0.0965 | 0.06367 | 0 |
| B2 | 10 | 1 | 0.1763 | 0.1763 | 0.02591 | 0 |
| B2 | 20 | 1 | 1.4311 | 1.4311 | 0.02629 | 0 |
| B2 | 40 | 1 | 4.3926 | 4.3926 | 0.02161 | 0 |
| M1 | 4 | 1 | 0.0653 | 0.0653 | 0.05915 | 0 |
| M1 | 10 | 1 | 0.0761 | 0.0761 | 0.03719 | 0 |
| M1 | 20 | 1 | 0.1706 | 0.1706 | 0.04106 | 0 |
| M1 | 40 | 1 | 0.4258 | 0.4258 | 0.04931 | 0 |
| M2 | 4 | 1 | 0.0642 | 0.0642 | 0.05880 | 0 |
| M2 | 10 | 1 | 0.3237 | 0.3237 | 0.02432 | 0 |
| M2 | 20 | 1 | 1.7731 | 1.7731 | 0.02212 | 0 |
| M2 | 40 | 1 | 4.3151 | 4.3151 | 0.01908 | 0 |
| M3 | 4 | 1 | 0.0470 | 0.0470 | 0.05880 | 0 |
| M3 | 10 | 1 | 0.3686 | 0.3686 | 0.02453 | 0 |
| M3 | 20 | 1 | 0.6723 | 0.6723 | 0.02366 | 0 |
| M3 | 40 | 1 | 4.2179 | 4.2179 | 0.01899 | 0 |

M3 vs B0 wins / ties / losses: 4 / 0 / 0

M3 vs B1 wins / ties / losses: 3 / 1 / 0

M3 vs B2 wins / ties / losses: 4 / 0 / 0

M3 vs M1 wins / ties / losses: 4 / 0 / 0

M3 vs M2 wins / ties / losses: 1 / 1 / 2

## Evaluation status

Held-out evaluation has not run. 13/108 development cases have at least one recorded trial. The 3× target is unverified.

## Current visualization

![Development quality and runtime. Caption and scope are recorded below.](figures/current_results/development_overview.png)

See current_results_tables.md for fleet-level objective and runtime tables and the full figure caption.