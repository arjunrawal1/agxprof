import Foundation

public struct ProfileDiffResult: Codable, Sendable, Equatable {
    public let kernelName: String
    public let baselineMedianMs: Double
    public let candidateMedianMs: Double
    public let deltaPercent: Double
    public let isRegression: Bool

    public init(
        kernelName: String,
        baselineMedianMs: Double,
        candidateMedianMs: Double,
        deltaPercent: Double,
        isRegression: Bool
    ) {
        self.kernelName = kernelName
        self.baselineMedianMs = baselineMedianMs
        self.candidateMedianMs = candidateMedianMs
        self.deltaPercent = deltaPercent
        self.isRegression = isRegression
    }
}

public enum ReportFormatter {
    public static func encodeJSON<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(value)
        return String(decoding: data, as: UTF8.self)
    }

    public static func formatDeviceSummary(_ info: GPUDeviceInfo) -> String {
        let cores = info.gpuCoreCount.map { "\($0) GPU cores" } ?? "unknown GPU cores"
        let memGB = String(format: "%.1f GB", Double(info.recommendedMaxWorkingSetSize) / 1e9)
        let tgKB = info.maxThreadgroupMemoryLength / 1024
        let stageCounters = info.supportsStageBoundaryCounters ? "stage-boundary timestamps" : "command-buffer timestamps"
        return """
        agxprof v\(AgxCore.version) — \(info.name) (\(cores) | \(info.architectureName))
          Unified Memory:   \(info.hasUnifiedMemory ? "yes" : "no") (max working set: \(memGB))
          Threadgroup Mem:  \(tgKB) KB max | Max TG threads: \(info.maxThreadsPerThreadgroupWidth)
          Counter Sampling: \(stageCounters) (sets: \(info.counterSets.joined(separator: ", ")))
        """
    }

    public static func formatAIRSummary(_ analysis: AIRKernelAnalysis) -> String {
        let i = analysis.instructions
        let m = analysis.memory
        let ai = String(format: "%.2f", analysis.staticArithmeticIntensity)
        let spillNote = m.hasSpillRisk
            ? "YES (\(m.privateStackAllocas) allocas, \(m.privateStackLoads) ld / \(m.privateStackStores) st)"
            : "none"
        return """
        Kernel: \(analysis.name) (\(analysis.totalIRInstructions) AIR instructions)
          Compute Ops:   \(i.fpFMA) FMA | \(i.fpAddSubMul) FP ALU | \(i.simdgroupMMA) simdgroup_mma | \(i.specialFunctions) SFU | \(i.integerOps) INT
          Memory Ops:    device \(m.deviceLoads) ld / \(m.deviceStores) st | tg \(m.threadgroupLoads) ld / \(m.threadgroupStores) st | const \(m.constantLoads) ld
          Sync/Atomics:  \(i.threadgroupBarriers) wg_barrier | \(i.simdgroupBarriers) sg_barrier | \(i.atomics) atomic
          Stack Spills:  \(spillNote)
          Static AI:     \(ai) FLOP/B (est. \(Int(i.estimatedStaticFLOPs)) FLOPs / \(m.estimatedDeviceBytes) B)
        """
    }

    public static func compareMedianMs(
        kernelName: String,
        baselineMs: Double,
        candidateMs: Double,
        regressionThresholdPercent: Double
    ) -> ProfileDiffResult {
        let delta = baselineMs > 0 ? ((candidateMs - baselineMs) / baselineMs) * 100.0 : 0
        return ProfileDiffResult(
            kernelName: kernelName,
            baselineMedianMs: baselineMs,
            candidateMedianMs: candidateMs,
            deltaPercent: delta,
            isRegression: delta > regressionThresholdPercent
        )
    }
}
