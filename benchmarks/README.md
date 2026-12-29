# Benchmarks

Full-validation speed, time breakdown, and numerical parity comparison between unmodified upstream [`waymo-research/waymax`](https://github.com/waymo-research/waymax) and `waymaxFX` (`algo_exact` and `math_exact`) on the full **Waymo Open Motion Dataset (WOMD) v1.3.1** validation split (150 shards, 44,097 scenarios, 3,527,760 frames).

## 1. Environment & Methodology

- **Hardware**: single 100% exclusive NVIDIA GeForce RTX 4090 (24 GiB) + 16 pinned CPU cores, verified by a continuous GPU process watchdog (`foreign_poll_hits == 0`, `CLEAN_PASS`).
- **Software & commits**: Python 3.13, JAX 0.12.2, CUDA 13.2, PyTorch 2.16.0+cu132; `waymaxFX` (`59ed512`) vs. unmodified `waymo-research/waymax`.
- **Dataset & task**: full 44,097 WOMD v1.3.1 validation scenarios (`max_num_rg_points=30,000`, `max_num_objects=128`), 80-step closed-loop rollout (10 Hz, 8 s) with all 7 built-in metrics.
- **Timing scope**: **Wall Time** measures full end-to-end sweep time (TFRecord/slab reading, host-to-device transfer, and GPU simulation + metrics); **GPU Compute** isolates simulator stepping and metric computation. `waymaxFX` numbers are medians of 3 steady-state full-44,097 sweeps with JIT compile time listed separately.

## 2. Full 44,097-Scenario Speed & 3-Stage Breakdown (Built-in 7 Metrics)

| Implementation / Mode | Batch | Compile | Data Load / H2D | GPU Sim & Metrics | Total Wall Time | Wall Speedup (vs. Default / Tuned) | GPU Speedup (vs. Default / Tuned) | GPU Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Upstream `waymax` (Default) | 1 | 4.75 s | 893.37 s (`h2d` 689.78 s) | 412.09 s | 1,305.46 s | 1.00× / — | 1.00× / — | 107.0 sc/s |
| Upstream `waymax` (Tuned) | 64 | 5.08 s | 193.28 s (`h2d` 24.95 s) | 126.90 s | 320.17 s | 4.08× / 1.00× | 3.25× / 1.00× | 347.5 sc/s |
| **`waymaxFX` (`algo_exact`, `auto`, Path B CUDA)** | **512** | **0.18 s** | **2.35 s** | **0.166 s** | **2.516 s** | **518.95×** / **127.27×** | **2,484.0×** / **764.9×** | **265,810 sc/s** |
| **`waymaxFX` (`algo_exact`, `auto`, Path A XLA)** | **512** | **0.87 s** | **0.32 s** | **3.216 s** | **3.536 s** | **369.15×** / **90.54×** | **128.1×** / **39.5×** | **13,712 sc/s** |
| `waymaxFX` (`math_exact`, `auto`, Path A XLA) | 512 | 2.53 s | 0.42 s | 6.564 s | 6.982 s | 186.97× / 45.86× | 62.8× / 19.3× | 6,718 sc/s |

## 3. External PyTorch Model Closed-Loop Bridge (Full 44,097 Scenarios)

Evaluated with the same unmodified PyTorch MLP policy (`FP32`, identical weights) stepped across all 44,097 scenarios (80 steps/scenario) via `waymaxFX`'s zero-copy `ClosedLoopSession` vs. unmodified upstream Waymax (`bs=64` tuned):

| Implementation | Batch | Compile | Total Wall | GPU Total | Est. Policy GPU | Est. Non-Model Engine GPU | Wall Speedup | GPU Speedup | Non-Model Engine Speedup | Peak PyTorch VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Upstream `waymax` (Tuned) | 64 | 6.37 s | 425.82 s | 259.75 s | 56.84 s | 202.91 s | 1.00× | 1.00× | 1.00× | — |
| **`waymaxFX` (`ClosedLoopSession`, `auto`)** | **512** | **0.62 s** | **2.928 s** | **2.835 s** | **1.715 s** | **1.120 s** | **145.43×** | **91.62×** | **181.17×** | **26.56 MiB** |

- **Full-44,097 external-model parity**: `overlap_any` **`0.00000000`** (`0.52391319`), `offroad_any` **`0.00000000`** (`0.54593283`), `kinematic_infeasibility_any` **`0.00000000`**, `log_divergence_mean` diff `1.6e-7`, `sdc_wrongway_max` diff `8.5e-7`, `sdc_off_route_max` diff `1.36e-6`. Residual `sdc_progression_final` mean diff (`+0.002266`) comes from stationary-SDC cases where an untrained policy drifts `>150 m` and upstream `float32(sqrt(dx^2+dy^2))` quantizes 2.5× coarser than `dx^2+dy^2` in `argmin`.

## 4. Full-44,097 Per-Metric Parity & Dual-Mode Precision

### Built-in 7 Metrics (`max_num_rg_points=30,000`, All 44,097 Validation Scenarios)

| Metric | Upstream (`bs=1` / `bs=64`) | `waymaxFX` Path B (`algo_exact`) | `waymaxFX` Path A (`algo_exact`) | Abs Mean Diff (`algo` vs. Up) | `waymaxFX` (`math_exact`) |
|---|---:|---:|---:|---:|---:|
| `overlap_any` | 0.00632696 | 0.00632696 | 0.00632696 | **`0.00000000`** | 0.00625893 |
| `offroad_any` | 0.00673515 | 0.00673515 | 0.00673515 | **`0.00000000`** | 0.00707531 |
| `kinematic_infeasibility_any` | 0.00000000 | 0.00000000 | 0.00000000 | **`0.00000000`** | 0.00000000 |
| `log_divergence_mean` | 0.03878916 | 0.03878916 | 0.03878916 | **`0.00000000`** | 0.02042182 |
| `sdc_progression_final` | 0.97683451 | 0.97683451 | 0.97683451 | **`0.00000000`** | 0.98850044 |
| `sdc_wrongway_max` | 2.39354940 | 2.39354940 | 2.39354940 | **`0.00000000`** | 2.39358085 |
| `sdc_off_route_max` | 2.97408895 | 2.97408896 | 2.97408896 | **`1.00e-08`** | 2.97429589 |

- Path A (JAX XLA) and Path B (fused CUDA) agree identically (`0.00000000` difference across all 7 metrics over all 44,097 scenarios).

### `math_exact` ODE Accuracy vs. Float64 `DOP853` Reference (50 Sampled Scenarios, 4,000 Steps)

| Metric | `algo_exact` (Upstream Euler) | `math_exact` (Analytical ODE) | Error Reduction |
|---|---:|---:|---:|
| Mean 80-step position error | `0.013182 m` | `0.001287 m` | **10.24×** |
| Max 80-step position error | `0.267744 m` | `0.011008 m` | **24.32×** |

### Steady-State Microbenchmarks (3 Repeats, Same RTX 4090)

| Benchmark | Upstream (ms) | `algo_exact` (ms) | Speedup | `math_exact` (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| `dataloader_128sc_bs16` | 926.610 | 71.280 | **13.00×** | 71.320 | **12.99×** |
| `rollout_80_bs16` | 49.919 | 6.476 | **7.71×** | 10.927 | **4.57×** |
| `step_idm_bs16` | 2.542 | 0.606 | **4.19×** | 0.652 | **3.90×** |
| `metrics_all7_bs16` | 0.883 | 0.254 | **3.48×** | 0.360 | **2.45×** |
| `offroad_sdc_bs64` | 2.581 | 0.178 | **14.50×** | 0.380 | **6.79×** |

## 5. Reproducing Locally

```bash
python benchmarks/bench_waymax.py
```
