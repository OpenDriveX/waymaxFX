# Changelog

## [0.3.0](https://github.com/OpenDriveX/waymaxFX/compare/v0.2.1...v0.3.0) (2026-12-29)


### Features

* **eval,cuda,tracking:** add zero-copy ClosedLoopSession, CUDA XLA FFI whole-episode kernels, C++17 CPU eval engine, and opt-in Trackio summaries ([c0db44f](https://github.com/OpenDriveX/waymaxFX/commit/c0db44fd95e0fb25193f37c9bb1fa355edeb49df))


### Bug Fixes

* **dataloader,cuda:** fix compact slab rem==1 roadgraph break mismatch, guard unpack_rg_kernel bounds, and resolve 39 implicit-invariant bugs for 0.000000 offroad/overlap parity ([c0db44f](https://github.com/OpenDriveX/waymaxFX/commit/c0db44fd95e0fb25193f37c9bb1fa355edeb49df))


### Performance Improvements

* **dataloader,cuda:** single-phase C99 WOMD slab loader and compact GPU evaluation reaching 519x wall (2,484x GPU) on full 44,097 WOMD validation scenarios ([c0db44f](https://github.com/OpenDriveX/waymaxFX/commit/c0db44fd95e0fb25193f37c9bb1fa355edeb49df))


### Documentation

* **benchmarks:** refresh transparent stacked speed card and full-44k community benchmark report ([c0db44f](https://github.com/OpenDriveX/waymaxFX/commit/c0db44fd95e0fb25193f37c9bb1fa355edeb49df))


### Build System & Dependencies

* **deps:** add Windows C++17 compile flags and refresh uv.lock ([c0db44f](https://github.com/OpenDriveX/waymaxFX/commit/c0db44fd95e0fb25193f37c9bb1fa355edeb49df))

## [0.2.1](https://github.com/OpenDriveX/waymaxFX/compare/v0.2.0...v0.2.1) (2026-12-20)


### Features

* **typing:** add PEP 561 py.typed marker, cross-platform PR CI, and SHA-pinned Actions ([#4](https://github.com/OpenDriveX/waymaxFX/issues/4)) ([3701481](https://github.com/OpenDriveX/waymaxFX/commit/37014814be8f3b6f541e4567c128f02ac06263f4))
