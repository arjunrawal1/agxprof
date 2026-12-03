import AgxCore
import ArgumentParser
import Foundation

struct DiffCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "diff",
        abstract: "Compare baseline and candidate agxprof JSON profiles and optionally gate CI on regressions."
    )

    @Argument(help: "Baseline profile JSON path.")
    var baseline: String

    @Argument(help: "Candidate profile JSON path.")
    var candidate: String

    @Option(name: .long, help: "Regression threshold percentage for GPU median time (default: 5.0).")
    var threshold: Double = 5.0

    @Flag(name: .long, help: "Exit with non-zero status code when a regression is detected.")
    var failOnRegression: Bool = false

    @Flag(name: .long, help: "Render diff table as GitHub-flavored Markdown (ideal for PR comments).")
    var markdown: Bool = false

    @Flag(name: .long, help: "Emit diff report as JSON.")
    var json: Bool = false

    mutating func run() throws {
        guard FileManager.default.fileExists(atPath: baseline) else {
            throw AgxError.invalidConfiguration("Baseline file not found: \(baseline)")
        }
        guard FileManager.default.fileExists(atPath: candidate) else {
            throw AgxError.invalidConfiguration("Candidate file not found: \(candidate)")
        }

        let baseReport = try ProfileDiffer.loadReport(fromPath: baseline)
        let candReport = try ProfileDiffer.loadReport(fromPath: candidate)
        let diff = ProfileDiffer.diff(
            baseline: baseReport,
            candidate: candReport,
            thresholdPercent: threshold
        )

        if json {
            print(try ReportFormatter.encodeJSON(diff))
        } else if markdown {
            print(ProfileDiffer.formatMarkdown(diff))
        } else {
            print(ProfileDiffer.formatTerminal(diff))
        }

        if failOnRegression && diff.isRegression {
            throw ExitCode.failure
        }
    }
}
