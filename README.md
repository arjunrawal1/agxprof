# agxprof

Open-source CLI roofline profiler, LLVM AIR analyzer, and occupancy debugger for Apple Silicon Metal compute kernels.

## Overview

`agxprof` brings a scriptable, terminal-first kernel profiling workflow to Apple Silicon GPUs (M1–M5):

- **`agxprof bench`** — Calibrates empirical unified-memory DRAM, SLC/L2, threadgroup memory, and FP32/FP16/BF16/`simdgroup_matrix` compute ceilings on your Mac.
- **`agxprof inspect`** — Compiles `.metal` kernels (or disassembles `.air` / `.metallib`) via the Apple Metal toolchain to analyze LLVM AIR instructions, memory spaces (`device`, `constant`, `threadgroup`, stack `alloca`/spills), barriers, and `MTLComputePipelineState` limits.
- **`agxprof profile`** — Profiles compute kernels with warmed-up dispatches, stage-boundary `MTLCounterSampleBuffer` hardware timestamps, threadgroup-size sweeps, and ASCII/SVG roofline visualization.
- **`agxprof diff`** — Compares JSON profile baselines and gates GPU performance regressions in CI.

## Requirements

- macOS 14.0+ on Apple Silicon
- Xcode Command Line Tools / Metal toolchain (`xcrun metal`)
- Swift 5.10+ / Swift 6

## Building

```bash
swift build
swift test
```

## License

MIT — see [LICENSE](LICENSE).
