# Benchmarks

Full-scale validation speed and numerical accuracy comparison between unmodified upstream [`waymo-research/waymax`](https://github.com/waymo-research/waymax) and `waymaxFX` (`algo_exact` and `math_exact`).

## Setup

- Hardware: single NVIDIA GeForce RTX 4090 (same-card comparison under identical power/memory limits)
- Dataset: full **Waymo Open Motion Dataset (WOMD)** validation split — 44,097 scenarios (3,527,760 frames), 80-step closed-loop rollout with all 7 built-in metrics
- Protocol: end-to-end validation sweep plus 3-repeat steady-state microbenchmarks

## Full Validation Speed (44,097 Scenarios)

| Implementation / Mode | Batch | Compile (s) | Wall Time (s) | Wall Speedup | GPU Compute (s) | GPU Speedup | GPU Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream `waymax` | 64 | 5.02 | 189.87 | 1.00× | 128.76 | 1.00× | 342.5 sc/s |
| `waymaxFX` (`algo_exact`) | 128 | 1.68 | 67.81 | **2.80×** | 6.12 | **21.03×** | 7,200.4 sc/s |
| `waymaxFX` (`math_exact`) | 128 | 2.69 | 77.58 | **2.45×** | 12.29 | **10.48×** | 3,588.3 sc/s |

## Per-Metric Accuracy and Discrete Agreement (44,097 Scenarios)

| Metric | Upstream Mean | `algo_exact` Mean | `algo` MAE | `algo` Max Diff | Discrete / Frame Agreement (`algo`) | `math_exact` Mean |
|---|---:|---:|---:|---:|---:|---:|
| `overlap_any` | 0.013856 | 0.013856 | `0.000e+00` | `0.000e+00` | 100.00000% (0 / 44,097 sc) | 0.012223 |
| `overlap_sum` | 0.223031 | 0.223144 | `1.134e-04` | `1.000e+00` | 99.99986% (5 / 3,527,760 frames) | 0.200513 |
| `offroad_any` | 0.022133 | 0.022110 | `2.268e-05` | `1.000e+00` | 99.99773% (1 / 44,097 sc) | 0.019344 |
| `offroad_sum` | 0.629204 | 0.629181 | `1.134e-04` | `1.000e+00` | 99.99986% (5 / 3,527,760 frames) | 0.549743 |
| `kinematic_infeasibility_any` | 0.000000 | 0.000000 | `0.000e+00` | `0.000e+00` | 100.00000% (0 / 44,097 sc) | 0.000000 |
| `kinematic_infeasibility_sum` | 0.000000 | 0.000000 | `0.000e+00` | `0.000e+00` | 100.00000% (0 / 3,527,760 frames) | 0.000000 |
| `log_divergence_mean` | 0.180931 | 0.180931 | `3.322e-10` | `1.465e-05` | — | 0.160168 |
| `log_divergence_max` | 0.364897 | 0.364897 | `4.716e-10` | `2.079e-05` | — | 0.320475 |
| `sdc_wrongway_max` | 0.001591 | 0.001591 | `0.000e+00` | `0.000e+00` | — | 0.001595 |
| `sdc_wrongway_mean` | 0.000052 | 0.000052 | `0.000e+00` | `0.000e+00` | — | 0.000055 |
| `sdc_progression_final` | 0.972941 | 0.972941 | `9.219e-09` | `9.537e-07` | — | 0.984719 |
| `sdc_off_route_max` | 0.000368 | 0.000368 | `0.000e+00` | `0.000e+00` | — | 0.000368 |
| `sdc_off_route_mean` | 0.000012 | 0.000012 | `0.000e+00` | `0.000e+00` | — | 0.000012 |
| `final_x` | 1707.419556 | 1707.419556 | `0.000e+00` | `0.000e+00` | — | 1707.418457 |
| `final_y` | 273.972656 | 273.972656 | `6.921e-10` | `3.052e-05` | — | 273.972229 |
| `final_yaw` | -0.108713 | -0.108713 | `0.000e+00` | `0.000e+00` | — | -0.108713 |

### `math_exact` ODE Accuracy vs. Float64 `DOP853` Reference

Measured across 50 sampled WOMD scenarios (4,000 valid simulation steps):

| Metric | `algo_exact` (upstream Euler) | `math_exact` (analytical ODE) | Reduction |
|---|---:|---:|---:|
| Mean 80-step position error | `0.013182 m` | `0.001287 m` | **10.24×** |
| Max 80-step position error | `0.267744 m` | `0.011008 m` | **24.32×** |

## Steady-State Microbenchmarks (3 Repeats, Same GPU)

| Benchmark | Upstream (ms) | `algo_exact` (ms) | Speedup | `math_exact` (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| `dataloader_128sc_bs16` | 926.610 | 71.280 | **13.00×** | 71.320 | **12.99×** |
| `rollout_80_bs16` | 49.919 | 6.476 | **7.71×** | 10.927 | **4.57×** |
| `step_idm_bs16` | 2.542 | 0.606 | **4.19×** | 0.652 | **3.90×** |
| `metrics_all7_bs16` | 0.883 | 0.254 | **3.48×** | 0.360 | **2.45×** |
| `offroad_sdc_bs64` | 2.581 | 0.178 | **14.50×** | 0.380 | **6.79×** |

## Reproducing Locally

Run local rollout, dataloader, and metric benchmarks with [bench_waymax.py](bench_waymax.py):

```bash
python benchmarks/bench_waymax.py
```
