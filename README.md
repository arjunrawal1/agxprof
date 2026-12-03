# agxprof

**Open-source CLI roofline profiler, LLVM AIR static analyzer, and occupancy debugger for Apple Silicon Metal compute kernels.**

[![CI](https://github.com/arjunrawal1/agxprof/actions/workflows/ci.yml/badge.svg)](https://github.com/arjunrawal1/agxprof/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![macOS](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-black)](Package.swift)

`agxprof` brings a scriptable, terminal-first kernel profiling workflow to Apple Silicon GPUs (M1–M5) — filling the gap between `Nsight Compute` and Xcode's GUI-only `.gputrace` captures. It has **zero external runtime dependencies** beyond Apple's built-in Metal framework, IOKit, and Xcode Metal toolchain (`xcrun metal` / `xcrun metal-objdump`).

![Apple M1 Max Empirical Roofline](docs/assets/m1-max-roofline.svg)

---

## Key Capabilities

- **`agxprof bench`** — Empirically calibrates your host Mac's unified-memory DRAM (read/write/copy/triad), SLC/L2 cache, threadgroup memory (conflict-free vs. bank-conflict strided), FP32 FMA, FP16 FMA, native BF16 FMA (Apple9 / M3+), and `simdgroup_matrix` FP16/FP32 ceilings (burst and optional `--sustained` thermal soak), caching results under `~/.cache/agxprof/`.
- **`agxprof inspect`** — Compiles `.metal` source (or disassembles `.air` / `.metallib`) via Apple's built-in toolchain to parse LLVM AIR instructions (`FP32`/`FP16`/`BF16` FMA & ALU, `simdgroup_matrix`, SFU, INT, barriers, atomics, loops, memory spaces `addrspace(1/2/3)`, and `alloca` + `addrspace(0)` private stack spills) alongside live `MTLComputePipelineReflection`.
- **`agxprof profile`** — Executes warmed-up Metal dispatches with stage-boundary `MTLCounterSampleBuffer` hardware nanosecond timestamps, sub-50µs multi-dispatch batching, 1D/2D `--sweep-tg` threadgroup sweeps, 7-way bottleneck classification, actionable optimization hints, terminal ASCII roofline plots, and self-contained SVG / JSON exports.
- **`agxprof diff`** — Compares baseline vs. candidate JSON snapshots across GPU median/p95 time, bandwidth, TFLOP/s, occupancy, threadgroup memory, and AIR stack spills — with `--markdown` PR tables and `--fail-on-regression` CI exit codes.

---

## Verified Cross-Chip Calibration (Apple M1 Max vs. Apple M4)

Empirically calibrated with `agxprof bench --recalibrate` on bare-metal Apple Silicon:

| Hardware Ceiling / Metric | Apple M1 Max (32-core, `apple7` / `applegpu_g13s`) | Apple M4 (10-core, `apple9` / `applegpu_g16g`) |
| :--- | ---: | ---: |
| **DRAM Read (256 MB)** | 362.6 GB/s | 115.4 GB/s |
| **DRAM Write (256 MB)** | 361.9 GB/s | 106.6 GB/s |
| **DRAM Copy (256 MB)** | 360.5 GB/s | 100.1 GB/s |
| **DRAM Triad (256 MB)** | 359.2 GB/s | 98.6 GB/s |
| **SLC / L2 Read (8 MB)** | 1034.1 GB/s | 503.5 GB/s |
| **Threadgroup Memory (conflict-free)** | 2684.4 GB/s | 1470.7 GB/s |
| **Threadgroup Memory (32-way bank conflict)** | 755.1 GB/s (**3.56× penalty**) | 205.4 GB/s (**7.16× penalty**) |
| **FP32 FMA (Burst)** | 10.14 TFLOP/s *(ridge 28.0 FLOP/B)* | 3.88 TFLOP/s *(ridge 33.7 FLOP/B)* |
| **FP16 FMA (Burst)** | 10.20 TFLOP/s *(ridge 28.1 FLOP/B)* | 3.95 TFLOP/s *(ridge 34.2 FLOP/B)* |
| **BF16 FMA (Native `apple9`)** | unavailable *(Apple7)* | **3.91 TFLOP/s** *(ridge 33.9 FLOP/B)* |
| **`simdgroup_matrix` FP16** | 9.94 TFLOP/s | 4.03 TFLOP/s |
| **`simdgroup_matrix` FP32** | 9.16 TFLOP/s | 3.96 TFLOP/s |

On Apple M4, running `agxprof profile --workload examples/workloads/gemm_simdgroup.json` achieves **3.54 TFLOP/s** (`4.854 ms`, **87.9%** of M4's 4.03 TFLOP/s `simdgroup_matrix` FP16 ceiling, `MATRIX-BOUND`).

---

## Real Apple M1 Max Benchmark Suite

All measurements below were collected on a **32-core Apple M1 Max** (`applegpu_g13s`, 64 GB unified memory, macOS 26 / Xcode 27.1) against calibrated ceilings of **363 GB/s DRAM**, **869 GB/s SLC**, **10.30 TFLOP/s FP32/FP16**, and **10.22 TFLOP/s `simdgroup_matrix` FP16**:

| Example Kernel | Problem Size | Median GPU Time | Bandwidth | Compute | AI (FLOP/B) | Classification | Occupancy / TG Mem | AIR Spills |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| [`vector_add.metal`](examples/vector_add.metal) | 16.7M `float4` (768 MB) | `2.363 ms` | **340.9 GB/s** | 0.03 TFLOP/s | 0.08 | `DRAM-BOUND` | 100% / 0.0 KB | none |
| [`rmsnorm.metal`](examples/rmsnorm.metal) | 4096 × 4096 FP32 | `0.451 ms` | **297.4 GB/s** | 0.19 TFLOP/s | 0.62 | `DRAM-BOUND` | 100% / 0.1 KB | none |
| [`gemm_naive.metal`](examples/gemm_naive.metal) | 1024 × 1024 × 1024 FP32 | `3.175 ms` | 4.0 GB/s | **0.68 TFLOP/s** | 170.67 | `ALU-BOUND` | 100% / 0.0 KB | none |
| [`gemm_tiled.metal`](examples/gemm_tiled.metal) | 1024 × 1024 × 1024 FP32 | `1.029 ms` | 12.2 GB/s | **2.09 TFLOP/s** *(3.1×)* | 170.67 | `ALU-BOUND` | 75% / 8.3 KB | none |
| [`gemm_simdgroup.metal`](examples/gemm_simdgroup.metal) | 2048 × 2048 × 2048 FP16 | `3.144 ms` | 8.0 GB/s | **5.46 TFLOP/s** *(8.0×)* | 682.67 | `MATRIX-BOUND` | 100% / 4.0 KB | none |
| [`flash_attn_mini.metal`](examples/flash_attn_mini.metal) | 32h × 1024s × 64d FP32 | `9.782 ms` | 3.4 GB/s | **0.88 TFLOP/s** | 256.00 | `OCCUPANCY-LIMITED` | 50% / 8.0 KB | none |
| [`register_spill.metal`](examples/register_spill.metal) | 1M threads × 32-elem array | `1.717 ms` | 4.9 GB/s | 0.08 TFLOP/s | 16.00 | `OCCUPANCY-LIMITED` | 100% / 0.0 KB | **YES (128 B)** |

---

## Sample Outputs (Real M1 Max Runs)

### 1. Calibrate Your GPU Roofline (`agxprof bench`)

```bash
$ agxprof bench --recalibrate
```

```text
agxprof v0.1.0 — Apple M1 Max (32 GPU cores | applegpu_g13s)

Memory Ceilings (DRAM working set: 256 MB):
  DRAM Read:                  362.6 GB/s
  DRAM Write:                 361.9 GB/s
  DRAM Copy:                  360.5 GB/s
  DRAM Triad:                 359.2 GB/s
  SLC/L2 Read (8 MB):       1034.1 GB/s
  Threadgroup Memory:        2684.4 GB/s (bank-conflict strided: 755.1 GB/s, 3.56x penalty)

Compute Ceilings (Burst):
  FP32 FMA:                   10.14 TFLOP/s  (ridge: 28.0 FLOP/B)
  FP16 FMA:                   10.20 TFLOP/s  (ridge: 28.1 FLOP/B)
  BF16 FMA:                 unavailable (requires Apple9 / M3+ native BF16 ALU)
  simdgroup_matrix FP16:       9.94 TFLOP/s  (ridge: 27.4 FLOP/B)
  simdgroup_matrix FP32:       9.16 TFLOP/s  (ridge: 25.3 FLOP/B)
```

### 2. Inspect LLVM AIR & Catch Stack Spills (`agxprof inspect`)

```bash
$ agxprof inspect examples/register_spill.metal
```

```text
Kernel: register_spill_f32 (47 AIR instructions, 4 blocks, 2 branches, 2 loops)
  FP Ops:        FP32(1 FMA, 4 ALU) | FP16(0 FMA, 0 ALU) | BF16(0 FMA, 0 ALU) | div=0
  Matrix/SFU:    0 simdgroup_mma | 0 SFU | 8 INT | 3 conv
  Memory Ops:    device 2 ld / 1 st | tg 0 ld / 0 st | const 1 ld | sg_mat 0 ld / 0 st
  Sync/Atomics:  0 wg_barrier | 0 sg_barrier | 0 atomic
  Stack Spills:  YES (1 allocas, 128 B, 1 ld / 2 st)
  Static AI:     0.50 FLOP/B (est. 6 FLOPs / 12 B; static IR body only (kernel contains 2 loop(s); dynamic AI depends on trip count))
  Pipeline:      maxTG=1024 | simdWidth=32 | staticTGMem=0.0 KB | estOccupancy=100% (none (full theoretical occupancy))
  Bindings (3):
    buffer[0] inp: device float (read-only, size=4B, align=4B)
    buffer[1] out: device float (read-write, size=4B, align=4B)
    buffer[2] mask: device uint (read-only, size=4B, align=4B)
```

### 3. Profile, Sweep Threadgroups & Plot Roofline (`agxprof profile --sweep-tg`)

```bash
$ agxprof profile examples/rmsnorm.metal --workload examples/workloads/rmsnorm.json --sweep-tg
```

```text
agxprof v0.1.0 — Apple M1 Max (32 GPU cores | Ceilings: 363 GB/s DRAM, 10.3 TFLOP/s FP32)

Kernel: rmsnorm_f32  |  Dispatch (grid): (4096, 1, 1)  |  TG: (256, 1, 1) (8 simdgroups)
  GPU Time (median 50 runs):  0.449 ms   (min: 0.446 | p5: 0.447 | p95: 0.510 | CV: 14.5%)
  CPU Schedule Overhead:       0.045 ms   (timer: stage-boundary-counter)
  Achieved Bandwidth:          299.2 GB/s  (82.4% of DRAM ceiling)  [explicit (--bytes)]
  Achieved Compute:            0.19 TFLOP/s (1.8% of FP32 ceiling) [explicit (--flops)]
  Classification:              DRAM-BOUND  (AI: 0.62 FLOP/B | ridge: 28.4 FLOP/B | eff: 82.4%)
  Occupancy & TG Memory:       100% theoretical (4 TGs/core) | 0.1 KB / 32 KB TG mem | maxTG=1024
  AIR Static Summary:          0 FMA / 0 MMA / 3 dev_ld / 1 dev_st / 2 barriers / spills: none

Roofline (Apple M1 Max — FP32, ridge = 28.4 FLOP/B):
   10.3T ┤                                             ┼════════════════  ← FP32 ceiling (10.3 TFLOP/s)
         ┤                                    · ·   ╱╱╱
         ┤                                · ·    ╱╱╱
         ┤                              ·    ╱╱╱╱
         ┤                          · ·   ╱╱╱
         ┤                      · ·   ╱╱╱╱
    815G ┤                    ·    ╱╱╱
         ┤                · ·   ╱╱╱
         ┤            · ·   ╱╱╱╱
         ┤          ·    ╱╱★                                              ★ rmsnorm_f32 (DRAM-BOUND)
         ┤      · ·   ╱╱╱
         ┤  · ·   ╱╱╱╱
     52G ┤·      ╱
         └──────────────────────────────────────────────────────────────→ AI (FLOP/B)
             0.1              1                10               100
  Legend: ╱ DRAM 363 GB/s  · SLC 869 GB/s  ═ FP32 10.3 TFLOP/s  ★ Kernel

Threadgroup Sweep (ranked by median GPU time):
  TG Size       Median (ms)   p95 (ms)   BW (GB/s)   Compute (T)   Occupancy   Speedup
  ------------------------------------------------------------------------------------
* 256                0.448      0.467       299.7          0.19        100%     1.00x
  1024               0.456      0.508       294.7          0.18        100%     0.98x
  128                0.457      0.527       293.6          0.18        100%     0.98x
  64                 0.483      0.508       277.9          0.17        100%     0.93x
  512                0.508      0.530       264.0          0.16        100%     0.88x
  32                 0.558      0.579       240.5          0.15        100%     0.80x

Optimization Hints:
  - Kernel is DRAM-BOUND (AI=0.62 FLOP/B < ridge 28.4 FLOP/B, 82.4% of DRAM ceiling). Fuse elementwise ops, use FP16/BF16 storage, or tile into threadgroup memory to increase data reuse.
  - Sweep optimum: TG=256 (0.448 ms, 1.25x faster than TG=32 at 0.558 ms).
```

### 4. Diff Snapshots & Gate Regressions in CI (`agxprof diff`)

```bash
$ agxprof diff gemm_naive.json gemm_tiled.json --markdown --fail-on-regression --threshold 5
```

| Metric | Baseline | Candidate | Delta |
| :--- | ---: | ---: | ---: |
| GPU Median Time | 3.175 ms | 1.029 ms | -67.60% |
| GPU p95 Time | 3.195 ms | 1.113 ms | -65.17% |
| Achieved Bandwidth | 3.96 GB/s | 12.23 GB/s | +208.67% |
| Achieved Compute | 0.68 TFLOP/s | 2.09 TFLOP/s | +208.67% |
| Theoretical Occupancy | 100.0% | 75.0% | -25.00% |
| Threadgroup Memory | 0.00 KB | 8.31 KB | +0.00% |
| AIR Stack Spill Bytes | 0 B | 0 B | +0.00% |

---

## Installation

Requires macOS 14.0+ on Apple Silicon and Xcode Command Line Tools (`xcrun metal`).

### Homebrew (Recommended)

```bash
brew install arjunrawal1/tap/agxprof
```

### Prebuilt Binary (GitHub Releases)

Download the `arm64-apple-macosx` release tarball directly (avoids browser Gatekeeper quarantine):

```bash
curl -fsSL https://github.com/arjunrawal1/agxprof/releases/download/v0.1.0/agxprof-0.1.0-arm64-apple-macosx.tar.gz \
  | tar -xz -C /tmp && install -m 755 /tmp/agxprof-0.1.0-arm64-apple-macosx/agxprof /usr/local/bin/agxprof
```

Release archives and `.sha256` checksums are published on [GitHub Releases](https://github.com/arjunrawal1/agxprof/releases).

### Build from Source (SwiftPM)

```bash
git clone https://github.com/arjunrawal1/agxprof.git
cd agxprof
swift build -c release
cp .build/release/agxprof /usr/local/bin/agxprof
```

---

## CLI Reference

### `agxprof bench`
```bash
agxprof bench [--recalibrate] [--no-cache] [--sustained] [--soak-seconds 5] \
              [--dram-mb 256] [--slc-mb 8] [-o ceilings.json] [--json]
```

### `agxprof inspect`
```bash
agxprof inspect <file.metal|file.air|file.metallib|file.ll> \
                [--fn <kernel>] [--all] [--ir] [-I <dir>] [-D MACRO=VAL] \
                [--std metal3.2] [-O O2] [--json]
```

### `agxprof profile`
```bash
agxprof profile [<file.metal|file.metallib>] [--fn <kernel>] [--workload spec.json] \
                [--threads W[,H[,D]] | --grid W[,H[,D]]] [--tg W[,H[,D]]] \
                [--buffer '<idx>:<spec>']... [--tg-mem '<idx>:<bytes>']... \
                [--init zeros|ones|random|arange] [--warmup 10] [--iters 50] \
                [--sweep-tg] [--bytes N] [--flops N] [--precision fp32|fp16|bf16|mma_fp16|mma_fp32] \
                [--svg plot.svg] [-o report.json] [--json]
```

`<file.metal|file.metallib>` is optional when `--workload` JSON defines `"input"` (e.g. `agxprof profile --workload examples/workloads/gemm_simdgroup.json`).

Buffer `--buffer` syntax (quote in `zsh`/`bash` to prevent bracket globbing):
- Typed arrays: `'0:f32[1048576]'`, `'1:f16[2048,2048]'`, `'2:f32x4[16777216]'`, `'3:i32[4096]'`
- Raw byte size: `'0:bytes=64M'` (supports `K`, `M`, `G` suffixes)
- Scalar constants: `'2:f32=1.5'`, `'3:u32=1024,1024,1024'`
- Packed C/MSL structs: `'3:struct=u32:4096,f32:1e-5'` (respects natural 2/4/8-byte alignment)
- Any omitted buffer binding is automatically synthesized from `MTLComputePipelineReflection`.

### Workload JSON Schema (`--workload`)

```json
{
  "input": "../gemm_simdgroup.metal",
  "fn": "gemm_simdgroup_f16",
  "grid": "64,64",
  "tg": "128",
  "buffers": [
    "0:f16[2048,2048]",
    "1:f16[2048,2048]",
    "2:f16[2048,2048]",
    "3:u32=2048,2048,2048"
  ],
  "initMode": "random",
  "bytes": 25165824,
  "flops": 17179869184,
  "precision": "mma_fp16",
  "warmup": 10,
  "iters": 40
}
```

### `agxprof diff`
```bash
agxprof diff <baseline.json> <candidate.json> \
             [--threshold 5.0] [--fail-on-regression] [--markdown] [--json]
```

---

## GitHub Actions CI Integration

Use the included composite action (`action.yml`) on Apple Silicon runners to profile kernels and post regression diffs straight into the workflow summary:

```yaml
- name: Profile Metal kernel & gate regressions
  uses: arjunrawal1/agxprof@main
  with:
    kernel: examples/gemm_simdgroup.metal
    workload: examples/workloads/gemm_simdgroup.json
    baseline: benchmarks/baselines/gemm_simdgroup.json
    threshold: "5.0"
    fail-on-regression: "true"
    output-svg: roofline.svg
```

---

## Methodology & Honest Limitations

`agxprof` is designed to be transparent about what Apple's public Metal APIs can and cannot measure:

1. **Hardware Timestamps:** On Apple Silicon GPUs, `MTLDevice.counterSets` exposes only `timestamp` (`GPUTimestamp`), and `supportsCounterSampling(.atStageBoundary)` is `true` while `.atDispatchBoundary` is `false`. `agxprof` isolates every timed dispatch in its own `MTLComputeCommandEncoder` attached to a `.shared` `MTLCounterSampleBuffer` (which reports directly in nanoseconds on Apple Silicon), while recording `MTLCommandBuffer.kernelStartTime`/`kernelEndTime` to separate CPU scheduling overhead. For kernels under 50 µs, `agxprof` automatically batches multiple timed encoders per command buffer so GPU idle-ramp overhead doesn't distort measurements.
2. **Private Hardware Limiter Counters:** Unlike NVIDIA CUPTI / `ncu`, Apple does not expose low-level shader-core hardware performance counters (actual DRAM cache-hit ratio, ALU pipeline stalls, exact hardware register allocation count per thread) through any public programmatic Metal API. `agxprof` combines empirical roofline calibration, `MTLComputePipelineState` limits (`maxTotalThreadsPerThreadgroup`, `staticThreadgroupMemoryLength`, `threadExecutionWidth`), and LLVM AIR static analysis to give fast, scriptable, physically grounded diagnostics without Xcode's 50–100× `.gputrace` slowdown.
3. **Static vs. Dynamic FLOPs & Bytes:** LLVM AIR static analysis inspects the compiled IR body before runtime loop trip counts are known. When a kernel contains loops, `agxprof inspect` explicitly flags the static arithmetic intensity as unexpanded. For exact roofline placement on looped kernels (like GEMM or FlashAttention), pass algorithmic `--flops` and `--bytes` (or specify them in `--workload`), and `agxprof` always labels whether each metric came from explicit values or automatic estimation.
4. **FP16 & BF16 Architecture Differences:** Apple7 (M1 family) executes FP16 FMA at 1:1 with FP32 (~10.3 TFLOP/s on 32-core M1 Max) and does not include native BF16 hardware ALU support (`agxprof bench` explicitly gates native BF16 benchmarking to `MTLGPUFamily.apple9` / M3+ hardware).

---

## License

MIT — Copyright (c) 2026 Arjun Rawal. See [LICENSE](LICENSE).
