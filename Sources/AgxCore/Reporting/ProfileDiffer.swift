import Foundation

public struct MetricDelta: Codable, Sendable, Equatable {
    public let name: String
    public let unit: String
    public let baseline: Double
    public let candidate: Double
    public let deltaPercent: Double
    public let higherIsBetter: Bool

    public var isImprovement: Bool {
        higherIsBetter ? (candidate > baseline) : (candidate < baseline)
    }

    public init(
        name: String,
        unit: String,
        baseline: Double,
        candidate: Double,
        higherIsBetter: Bool
    ) {
        self.name = name
        self.unit = unit
        self.baseline = baseline
        self.candidate = candidate
        self.deltaPercent = baseline != 0 ? ((candidate - baseline) / abs(baseline)) * 100.0 : 0
        self.higherIsBetter = higherIsBetter
    }
}

public struct ProfileDiffReport: Codable, Sendable, Equatable {
    public let kernelName: String
    public let baselineDevice: String
    public let candidateDevice: String
    public let regressionThresholdPercent: Double
    public let isRegression: Bool
    public let regressionReasons: [String]
    public let metrics: [MetricDelta]
    public let baselineSpillRisk: Bool
    public let candidateSpillRisk: Bool
    public let baselineBottleneck: String
    public let candidateBottleneck: String

    public init(
        kernelName: String,
        baselineDevice: String,
        candidateDevice: String,
        regressionThresholdPercent: Double,
        isRegression: Bool,
        regressionReasons: [String],
        metrics: [MetricDelta],
        baselineSpillRisk: Bool,
        candidateSpillRisk: Bool,
        baselineBottleneck: String,
        candidateBottleneck: String
    ) {
        self.kernelName = kernelName
        self.baselineDevice = baselineDevice
        self.candidateDevice = candidateDevice
        self.regressionThresholdPercent = regressionThresholdPercent
        self.isRegression = isRegression
        self.regressionReasons = regressionReasons
        self.metrics = metrics
        self.baselineSpillRisk = baselineSpillRisk
        self.candidateSpillRisk = candidateSpillRisk
        self.baselineBottleneck = baselineBottleneck
        self.candidateBottleneck = candidateBottleneck
    }
}

public enum ProfileDiffer {
    public static func loadReport(fromPath path: String) throws -> ProfileReport {
        let url = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(ProfileReport.self, from: data)
    }

    public static func diff(
        baseline: ProfileReport,
        candidate: ProfileReport,
        thresholdPercent: Double = 5.0
    ) -> ProfileDiffReport {
        let medianDelta = MetricDelta(
            name: "GPU Median Time",
            unit: "ms",
            baseline: baseline.timing.medianMs,
            candidate: candidate.timing.medianMs,
            higherIsBetter: false
        )
        let p95Delta = MetricDelta(
            name: "GPU p95 Time",
            unit: "ms",
            baseline: baseline.timing.p95Ms,
            candidate: candidate.timing.p95Ms,
            higherIsBetter: false
        )
        let bwDelta = MetricDelta(
            name: "Achieved Bandwidth",
            unit: "GB/s",
            baseline: baseline.roofline.achievedBandwidthGBs,
            candidate: candidate.roofline.achievedBandwidthGBs,
            higherIsBetter: true
        )
        let compDelta = MetricDelta(
            name: "Achieved Compute",
            unit: "TFLOP/s",
            baseline: baseline.roofline.achievedTFLOPs,
            candidate: candidate.roofline.achievedTFLOPs,
            higherIsBetter: true
        )
        let occDelta = MetricDelta(
            name: "Theoretical Occupancy",
            unit: "%",
            baseline: baseline.occupancy.theoreticalOccupancyPercent,
            candidate: candidate.occupancy.theoreticalOccupancyPercent,
            higherIsBetter: true
        )
        let tgMemDelta = MetricDelta(
            name: "Threadgroup Memory",
            unit: "KB",
            baseline: Double(baseline.occupancy.totalThreadgroupMemoryBytes) / 1024.0,
            candidate: Double(candidate.occupancy.totalThreadgroupMemoryBytes) / 1024.0,
            higherIsBetter: false
        )
        let spillBytesDelta = MetricDelta(
            name: "AIR Stack Spill Bytes",
            unit: "B",
            baseline: Double(baseline.air?.memory.privateStackBytes ?? 0),
            candidate: Double(candidate.air?.memory.privateStackBytes ?? 0),
            higherIsBetter: false
        )

        var reasons: [String] = []
        if medianDelta.deltaPercent > thresholdPercent {
            reasons.append(String(
                format: "GPU median time regressed by +%.2f%% (%.3f ms -> %.3f ms, threshold %.1f%%)",
                medianDelta.deltaPercent, baseline.timing.medianMs, candidate.timing.medianMs, thresholdPercent
            ))
        }
        let baseSpill = baseline.air?.memory.hasSpillRisk ?? false
        let candSpill = candidate.air?.memory.hasSpillRisk ?? false
        if !baseSpill && candSpill {
            reasons.append("New LLVM AIR register spill risk introduced (\(candidate.air?.memory.privateStackAllocas ?? 0) allocas, \(candidate.air?.memory.privateStackBytes ?? 0) B)")
        }

        return ProfileDiffReport(
            kernelName: candidate.kernelName,
            baselineDevice: baseline.device.name,
            candidateDevice: candidate.device.name,
            regressionThresholdPercent: thresholdPercent,
            isRegression: !reasons.isEmpty,
            regressionReasons: reasons,
            metrics: [medianDelta, p95Delta, bwDelta, compDelta, occDelta, tgMemDelta, spillBytesDelta],
            baselineSpillRisk: baseSpill,
            candidateSpillRisk: candSpill,
            baselineBottleneck: baseline.roofline.bottleneck.rawValue,
            candidateBottleneck: candidate.roofline.bottleneck.rawValue
        )
    }

    public static func formatTerminal(_ diff: ProfileDiffReport) -> String {
        var lines: [String] = []
        let status = diff.isRegression ? "REGRESSION DETECTED" : "PASS"
        lines.append("agxprof diff — \(diff.kernelName) [\(status)] (threshold: \(String(format: "%.1f%%", diff.regressionThresholdPercent)))")
        if diff.baselineDevice != diff.candidateDevice {
            lines.append("  Warning: hardware mismatch (\(diff.baselineDevice) vs \(diff.candidateDevice))")
        }
        lines.append("  Bottleneck: \(diff.baselineBottleneck) -> \(diff.candidateBottleneck)")
        lines.append("  AIR Spills: \(diff.baselineSpillRisk ? "YES" : "none") -> \(diff.candidateSpillRisk ? "YES" : "none")")
        lines.append("")
        lines.append(pad("Metric", 24) + pad("Baseline", 14) + pad("Candidate", 14) + "Delta")
        lines.append(String(repeating: "-", count: 64))
        for m in diff.metrics {
            let bStr = formatMetricValue(m.baseline, unit: m.unit)
            let cStr = formatMetricValue(m.candidate, unit: m.unit)
            let sign = m.deltaPercent >= 0 ? "+" : ""
            let dStr = String(format: "%@%.2f%%", sign, m.deltaPercent)
            lines.append(pad(m.name, 24) + pad(bStr, 14) + pad(cStr, 14) + dStr)
        }
        if !diff.regressionReasons.isEmpty {
            lines.append("")
            lines.append("Regressions:")
            for r in diff.regressionReasons {
                lines.append("  - \(r)")
            }
        }
        return lines.joined(separator: "\n")
    }

    public static func formatMarkdown(_ diff: ProfileDiffReport) -> String {
        let badge = diff.isRegression ? "**REGRESSION**" : "**PASS**"
        var lines: [String] = []
        lines.append("### agxprof diff — `\(diff.kernelName)` (\(badge))")
        lines.append("")
        lines.append("- **Device:** \(diff.candidateDevice)")
        lines.append("- **Bottleneck:** `\(diff.baselineBottleneck)` -> `\(diff.candidateBottleneck)`")
        lines.append("- **Regression Threshold:** `\(String(format: "%.1f%%", diff.regressionThresholdPercent))`")
        lines.append("")
        lines.append("| Metric | Baseline | Candidate | Delta |")
        lines.append("| :--- | ---: | ---: | ---: |")
        for m in diff.metrics {
            let bStr = formatMetricValue(m.baseline, unit: m.unit)
            let cStr = formatMetricValue(m.candidate, unit: m.unit)
            let sign = m.deltaPercent >= 0 ? "+" : ""
            let dStr = String(format: "%@%.2f%%", sign, m.deltaPercent)
            lines.append("| \(m.name) | \(bStr) | \(cStr) | \(dStr) |")
        }
        if !diff.regressionReasons.isEmpty {
            lines.append("")
            lines.append("**Regressions:**")
            for r in diff.regressionReasons {
                lines.append("- \(r)")
            }
        }
        return lines.joined(separator: "\n")
    }

    private static func formatMetricValue(_ value: Double, unit: String) -> String {
        if unit == "ms" {
            return String(format: "%.3f ms", value)
        } else if unit == "B" {
            return String(format: "%.0f B", value)
        } else if unit == "%" {
            return String(format: "%.1f%%", value)
        }
        return String(format: "%.2f %@", value, unit)
    }

    private static func pad(_ s: String, _ width: Int) -> String {
        if s.count >= width { return s + " " }
        return s + String(repeating: " ", count: width - s.count)
    }
}
