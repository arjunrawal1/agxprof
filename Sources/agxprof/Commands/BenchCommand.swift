import AgxCore
import ArgumentParser
import Foundation

struct BenchCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "bench",
        abstract: "Probe host Apple Silicon GPU capabilities and calibrate empirical roofline ceilings."
    )

    @Flag(name: .long, help: "Output hardware and calibration data as JSON.")
    var json: Bool = false

    @Flag(name: .long, help: "Also measure sustained ceilings under thermal load.")
    var sustained: Bool = false

    @Option(name: .shortAndLong, help: "Write calibrated ceilings JSON to this path.")
    var output: String?

    mutating func run() throws {
        let info = try GPUDeviceInfo.detectDefault()
        if json {
            print(try ReportFormatter.encodeJSON(info))
        } else {
            print(ReportFormatter.formatDeviceSummary(info))
            print("\nRoofline microbenchmark calibration will be enabled in the next milestone.")
        }
    }
}
