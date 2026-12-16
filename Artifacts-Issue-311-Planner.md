# Planner stability

Each replay calibrates anew, constructs fresh execution contexts and scores the entire 585-row catalog. The budget covers only the logical device arena. CPU 0 runs the harness. Busy adds a CPU-bound process on its SMT sibling CPU 1. Seeds 271–274 change the order. All four conditions reuse known workloads.

Run | Admitted / refused / driver OOM | Median / worst warm regret (%) | Placement median (%) | Deadline misses (3 ms p95) | Calibration + cold qualification (ms)
--- | --- | --- | --- | --- | ---
planner-0-alone | 358 / 227 / 0 | 48.74 / 433.04 | 57.61 | 3/4 | 818.8 + 1229.4
planner-1-busy | 358 / 227 / 0 | 52.67 / 362.13 | 28.48 | 3/4 | 731.0 + 890.6
planner-2-busy | 358 / 227 / 0 | 0.00 / 161.11 | 0.00 | 3/4 | 729.9 + 786.1
planner-3-alone | 358 / 227 / 0 | 0.00 / 134.32 | 2.34 | 3/4 | 677.2 + 729.4

Each cell uses the 38th smallest of 40 scheduled-arrival-to-completion times. Throughput divides 40 by time from first arrival to final completion. The oracle considers both periods and only plans meeting 3 ms. Misses have no numerical regret. A zero in the feasible column means no feasible oracle.

Run | Arena MiB | Selected plan | Period ms | p95 ms | Completed/s | Feasible | Outcome
--- | --- | --- | --- | --- | --- | --- | ---
planner-0-alone | 10.5 | fused-r0-c2-d2-reuse | 0.75 | 4.67 | 1153.4 | 5 | slo_miss
planner-0-alone | 14 | fused-r0-c2-d2-reuse | 0.75 | 32.02 | 623.5 | 29 | slo_miss
planner-0-alone | 17 | cpu-r0-c2-d2-reuse | 1.5 | 13.68 | 547.0 | 2 | slo_miss
planner-0-alone | 23.5 | cpu-r6-c1-d1-fresh | 0.75 | 1.14 | 1355.5 | 34 | ok
planner-1-busy | 10.5 | fused-r0-c1-d1-reuse | 0.75 | 56.52 | 445.9 | 3 | slo_miss
planner-1-busy | 14 | fused-r0-c1-d2-reuse | 0.75 | 16.93 | 843.7 | 32 | slo_miss
planner-1-busy | 17 | cpu-r0-c2-d2-reuse | 0.75 | 35.83 | 587.4 | 1 | slo_miss
planner-1-busy | 23.5 | cpu-r6-c1-d1-fresh | 0.75 | 0.46 | 1355.7 | 37 | ok
planner-2-busy | 10.5 | cpu-r0-c1-d2-reuse | 0.75 | 15.72 | 873.7 | 6 | slo_miss
planner-2-busy | 14 | cpu-r6-c1-d1-fresh | 0.75 | 3.76 | 1200.7 | 37 | slo_miss
planner-2-busy | 17 | cpu-r0-c2-d2-reuse | 0.75 | 96.19 | 306.9 | 2 | slo_miss
planner-2-busy | 23.5 | cpu-r6-c1-d1-fresh | 0.75 | 0.59 | 1340.4 | 42 | ok
planner-3-alone | 10.5 | fused-r0-c1-d1-reuse | 0.75 | 33.64 | 613.4 | 4 | slo_miss
planner-3-alone | 14 | fused-r0-c1-d2-reuse | 0.75 | 20.08 | 795.4 | 28 | slo_miss
planner-3-alone | 17 | cpu-r0-c1-d1-reuse | 0.75 | 40.99 | 561.0 | 1 | slo_miss
planner-3-alone | 23.5 | cpu-r6-c1-d1-fresh | 0.75 | 0.66 | 1351.0 | 39 | ok

## planner-0-alone estimated recovery against the current per-transfer selector

This estimate charges all independent component calibration to a single deployment plus the observed difference in setup, first completion and release. Subsequent calls use the measured warm medians. The estimate assumes stationary service on this host. The last column additionally charges the full cold Triton import and qualification. A dash means the selected plan has no warm saving. CPU search and common CUDA initialization are itemized in the [planner report](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue271/README.md).

| Workload | Budget MiB | Per-transfer ms | Joint ms | Saved per warm call ms | Calls to recover calibration and lifecycle difference | Calls including cold qualification |
|---|---:|---:|---:|---:|---:|---:|
| train | 7 | 0.61 | 1.08 | -0.48 | — | — |
| train | 12 | 1.27 | 0.79 | 0.48 | 1705 | 4265 |
| held_capacity | 11 | 1.12 | 1.91 | -0.79 | — | — |
| held_capacity | 14 | 0.99 | 1.01 | -0.02 | — | — |
| held_capacity | 18 | 1.04 | 0.30 | 0.74 | 1111 | 2776 |
| held_tail | 10.5 | 1.58 | 0.98 | 0.61 | 1345 | 3370 |
| held_tail | 14 | 1.78 | 2.55 | -0.78 | — | — |
| held_final | 17 | 2.15 | 1.26 | 0.89 | 920 | 2300 |
| held_final | 23.5 | 1.03 | 0.62 | 0.41 | 1991 | 4971 |

## planner-1-busy estimated recovery against the current per-transfer selector

This estimate charges all independent component calibration to a single deployment plus the observed difference in setup, first completion and release. Subsequent calls use the measured warm medians. The estimate assumes stationary service on this host. The last column additionally charges the full cold Triton import and qualification. A dash means the selected plan has no warm saving. CPU search and common CUDA initialization are itemized in the [planner report](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue271/README.md).

| Workload | Budget MiB | Per-transfer ms | Joint ms | Saved per warm call ms | Calls to recover calibration and lifecycle difference | Calls including cold qualification |
|---|---:|---:|---:|---:|---:|---:|
| train | 7 | 0.71 | 0.75 | -0.04 | — | — |
| train | 12 | 1.33 | 0.69 | 0.64 | 1146 | 2540 |
| held_capacity | 11 | 2.31 | 1.69 | 0.62 | 1173 | 2603 |
| held_capacity | 14 | 1.09 | 0.59 | 0.50 | 1479 | 3276 |
| held_capacity | 18 | 2.12 | 0.11 | 2.01 | 364 | 808 |
| held_tail | 10.5 | 1.15 | 2.31 | -1.15 | — | — |
| held_tail | 14 | 0.97 | 1.17 | -0.20 | — | — |
| held_final | 17 | 1.43 | 1.60 | -0.17 | — | — |
| held_final | 23.5 | 1.26 | 0.23 | 1.03 | 710 | 1573 |

## planner-2-busy estimated recovery against the current per-transfer selector

This estimate charges all independent component calibration to a single deployment plus the observed difference in setup, first completion and release. Subsequent calls use the measured warm medians. The estimate assumes stationary service on this host. The last column additionally charges the full cold Triton import and qualification. A dash means the selected plan has no warm saving. CPU search and common CUDA initialization are itemized in the [planner report](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue271/README.md).

| Workload | Budget MiB | Per-transfer ms | Joint ms | Saved per warm call ms | Calls to recover calibration and lifecycle difference | Calls including cold qualification |
|---|---:|---:|---:|---:|---:|---:|
| train | 7 | 1.45 | 0.58 | 0.88 | 835 | 1733 |
| train | 12 | 0.91 | 0.25 | 0.65 | 1118 | 2319 |
| held_capacity | 11 | 1.05 | 0.94 | 0.11 | 6435 | 13364 |
| held_capacity | 14 | 2.17 | 0.85 | 1.33 | 551 | 1144 |
| held_capacity | 18 | 1.06 | 0.12 | 0.94 | 774 | 1606 |
| held_tail | 10.5 | 1.92 | 1.02 | 0.91 | 806 | 1673 |
| held_tail | 14 | 1.75 | 0.23 | 1.53 | 479 | 993 |
| held_final | 17 | 1.24 | 3.23 | -1.99 | — | — |
| held_final | 23.5 | 1.13 | 0.13 | 1.00 | 730 | 1514 |

## planner-3-alone estimated recovery against the current per-transfer selector

This estimate charges all independent component calibration to a single deployment plus the observed difference in setup, first completion and release. Subsequent calls use the measured warm medians. The estimate assumes stationary service on this host. The last column additionally charges the full cold Triton import and qualification. A dash means the selected plan has no warm saving. CPU search and common CUDA initialization are itemized in the [planner report](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue271/README.md).

| Workload | Budget MiB | Per-transfer ms | Joint ms | Saved per warm call ms | Calls to recover calibration and lifecycle difference | Calls including cold qualification |
|---|---:|---:|---:|---:|---:|---:|
| train | 7 | 0.81 | 0.33 | 0.48 | 1420 | 2948 |
| train | 12 | 0.66 | 0.28 | 0.38 | 1797 | 3730 |
| held_capacity | 11 | 2.21 | 0.93 | 1.28 | 528 | 1096 |
| held_capacity | 14 | 1.28 | 1.38 | -0.10 | — | — |
| held_capacity | 18 | 1.10 | 0.28 | 0.82 | 821 | 1705 |
| held_tail | 10.5 | 1.62 | 0.77 | 0.85 | 794 | 1652 |
| held_tail | 14 | 1.73 | 1.23 | 0.50 | 1350 | 2808 |
| held_final | 17 | 1.43 | 1.82 | -0.38 | — | — |
| held_final | 23.5 | 1.15 | 0.21 | 0.94 | 723 | 1499 |
