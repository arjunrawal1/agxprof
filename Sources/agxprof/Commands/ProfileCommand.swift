import AgxCore
import ArgumentParser
import Foundation

struct ProfileCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "profile",
        abstract: "Profile a Metal compute kernel with hardware timestamps, threadgroup sweeps, and roofline analysis."
    )

    @Argument(help: "Path to a .metal source file or .metallib archive.")
    var input: String

    @Option(name: .long, help: "Kernel function name to profile.")
    var fn: String

    @Option(name: .long, help: "Number of timed GPU dispatches after warmup.")
    var runs: Int = 50

    @Option(name: .long, help: "Number of warmup dispatches before timing.")
    var warmup: Int = 10

    @Flag(name: .long, help: "Sweep threadgroup sizes to find optimal occupancy and throughput.")
    var sweepTg: Bool = false

    @Option(name: .long, help: "Export profile JSON report to this path.")
    var jsonOut: String?

    @Option(name: .long, help: "Export roofline SVG chart to this path.")
    var svgOut: String?

    mutating func run() throws {
        let info = try GPUDeviceInfo.detectDefault()
        print(ReportFormatter.formatDeviceSummary(info))
        print("Target kernel: \(fn) (\(input)) | warmup=\(warmup), runs=\(runs), sweepTg=\(sweepTg)")
        print("Full kernel dispatch profiling harness will be implemented in the runner milestone.")
    }
}
