import AgxCore
import ArgumentParser
import Foundation

struct BenchCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "bench",
        abstract: "Calibrate empirical Apple Silicon GPU memory (DRAM, SLC, threadgroup) and compute (FP32, FP16, BF16, MMA) roofline ceilings."
    )

    @Flag(name: .long, help: "Force fresh calibration even if cached ceilings exist.")
    var recalibrate: Bool = false

    @Flag(name: .long, help: "Do not read or write the ~/.cache/agxprof calibration cache.")
    var noCache: Bool = false

    @Flag(name: .long, help: "Also run a thermal soak to measure sustained ceilings.")
    var sustained: Bool = false

    @Option(name: .long, help: "Thermal soak duration in seconds when --sustained is enabled.")
    var soakSeconds: Double = 5.0

    @Option(name: .long, help: "DRAM working set size in MB (default: 256).")
    var dramMb: Int = 256

    @Option(name: .long, help: "SLC working set size in MB (default: 8).")
    var slcMb: Int = 8

    @Option(name: .shortAndLong, help: "Write calibrated ceilings JSON to this file path.")
    var output: String?

    @Flag(name: .long, help: "Output calibrated ceilings as JSON to stdout.")
    var json: Bool = false

    mutating func run() throws {
        let info = try GPUDeviceInfo.detectDefault()
        var ceilings: RooflineCeilings?
        var usedCachePath: String?

        if !noCache && !recalibrate && !sustained {
            if let cached = CalibrationCache.load(for: info) {
                ceilings = cached
                usedCachePath = CalibrationCache.cacheURL(for: info).path + " (cached; pass --recalibrate to re-measure)"
            }
        }

        if ceilings == nil {
            let config = BenchmarkConfig(
                dramBytes: max(16, dramMb) * 1024 * 1024,
                slcBytes: max(2, slcMb) * 1024 * 1024,
                measureSustained: sustained,
                soakSeconds: soakSeconds
            )
            let showProgress = !json
            let measured = try RooflineBenchmarker.calibrate(config: config) { msg in
                if showProgress {
                    fputs("  \(msg)\n", stderr)
                }
            }
            ceilings = measured
            if !noCache {
                let savedURL = try CalibrationCache.save(measured, for: info)
                usedCachePath = savedURL.path
            }
        }

        guard let finalCeilings = ceilings else {
            throw AgxError.invalidConfiguration("Calibration produced no ceilings.")
        }

        if let outPath = output {
            let jsonStr = try ReportFormatter.encodeJSON(finalCeilings)
            try jsonStr.write(toFile: outPath, atomically: true, encoding: .utf8)
        }

        if json {
            print(try ReportFormatter.encodeJSON(finalCeilings))
        } else {
            print(ReportFormatter.formatCeilingsReport(finalCeilings, cachePath: usedCachePath))
        }
    }
}
