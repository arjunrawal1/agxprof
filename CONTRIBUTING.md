# Contributing to agxprof

Contributions are welcome — from new Apple Silicon chip calibrations (M1–M5) and LLVM AIR instruction matchers to example ML/HPC Metal kernels and visualization improvements.

## Development Setup

Requirements:
- macOS 14.0+ on Apple Silicon
- Xcode Command Line Tools (`xcrun metal`, `xcrun metal-objdump`)
- Swift 5.10+ / Swift 6

```bash
git clone https://github.com/arjunrawal1/agxprof.git
cd agxprof
swift build
swift test
```

## Guidelines

1. **Keep zero external runtime dependencies** beyond `swift-argument-parser` and Apple system frameworks (`Metal`, `IOKit`, `Foundation`).
2. **Verify against real hardware** whenever modifying microbenchmarks (`RooflineBenchmarker.swift`) or timing logic (`MetalTimestampTimer`), checking for compiler dead-code elimination (DCE) and realistic physical ceilings.
3. **Preserve Swift 6 concurrency safety** (`swift build -Xswiftc -swift-version -Xswiftc 6` must pass cleanly).
4. **Ensure CI tests degrade gracefully** on virtualized macOS runners (`XCTSkip` when `MTLCreateSystemDefaultDevice() == nil`, relaxed throughput bounds on paravirtualized GPUs).
5. **Add tests** in `Tests/AgxCoreTests/` for new AIR instruction patterns, buffer specs, roofline rules, or diff metrics.

## Submitting Pull Requests

- Keep commits focused and descriptive.
- Include `agxprof bench` or `agxprof profile` output from your Apple Silicon machine when reporting hardware-specific changes.
