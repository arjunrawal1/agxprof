import AgxCore
import ArgumentParser
import Foundation

struct DiffCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "diff",
        abstract: "Compare two agxprof JSON profiles and optionally fail CI on performance regressions."
    )

    @Argument(help: "Baseline profile JSON path.")
    var baseline: String

    @Argument(help: "Candidate profile JSON path.")
    var candidate: String

    @Option(name: .long, help: "Fail with non-zero exit code if GPU median time regresses above this percentage.")
    var failOnRegression: Double?

    @Flag(name: .long, help: "Emit diff report as JSON.")
    var json: Bool = false

    mutating func run() throws {
        guard FileManager.default.fileExists(atPath: baseline) else {
            throw AgxError.invalidConfiguration("Baseline file not found: \(baseline)")
        }
        guard FileManager.default.fileExists(atPath: candidate) else {
            throw AgxError.invalidConfiguration("Candidate file not found: \(candidate)")
        }
        print("Comparing \(baseline) vs \(candidate) (threshold: \(failOnRegression.map { "\($0)%" } ?? "none"))")
    }
}
