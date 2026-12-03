# Changelog

All notable changes to `agxprof` will be documented in this file.

## [0.1.0] - 2026-12-03

### Added
- **`agxprof bench`**: Empirical hardware roofline calibrator measuring unified DRAM (read/write/copy/triad), SLC/L2 read, 32-bit threadgroup memory (conflict-free stride-1 vs. 32-way bank-conflict stride-32), FP32 FMA, FP16 FMA, native BF16 FMA (`apple9` / M3+), and `simdgroup_matrix` FP16/FP32 ceilings, with `--sustained` thermal soak mode and persistent JSON caching under `~/.cache/agxprof/`. Verified on Apple M1 Max (`apple7`, 32-core) and Apple M4 (`apple9`, 10-core).
- **`agxprof inspect`**: Zero-external-dependency LLVM AIR static analyzer supporting `.metal`, `.air`, `.metallib`, and `.ll` inputs via `xcrun metal -S -emit-llvm` and `xcrun metal-objdump -d`, paired with live `MTLComputePipelineState` / `MTLComputePipelineReflection` occupancy and binding diagnostics (including `bfloat` / `bfloat2` / `bfloat3` / `bfloat4`).
- **`agxprof profile`**: Precision Metal dispatch harness with stage-boundary `MTLCounterSampleBuffer` nanosecond hardware timing, sub-50µs multi-dispatch batching, 1D/2D `--sweep-tg` threadgroup sweep, flexible `--buffer` (`f32[N]`, `f16[M,N]`, `bytes=64M`, `u32=N`, `struct=u32:4096,f32:1e-5`) and `--workload` JSON specs (with optional `<input>` when `"input"` is specified in workload JSON), 7-way bottleneck classification, actionable optimization hints, terminal ASCII roofline plots, and self-contained SVG export.
- **`agxprof diff`**: CI regression gate comparing baseline and candidate JSON snapshots across GPU median/p95 time, bandwidth, TFLOP/s, occupancy, threadgroup memory, and AIR stack spills, with `--markdown`, `--json`, `--threshold`, and `--fail-on-regression`.
- **Example Suite (`examples/`)**: Seven real-world Metal kernels and workload JSONs (`vector_add`, `rmsnorm`, `gemm_naive`, `gemm_tiled`, `gemm_simdgroup`, `flash_attn_mini`, `register_spill`).
- **Distribution & CI**: Reusable GitHub Action (`action.yml`), release packaging workflow (`.github/workflows/release.yml`), and Homebrew formula (`Formula/agxprof.rb`).
