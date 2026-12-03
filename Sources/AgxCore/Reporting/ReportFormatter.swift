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
          GPU Families:     \(info.supportedFamilies.joined(separator: ", "))
          Counter Sampling: \(stageCounters) (sets: \(info.counterSets.joined(separator: ", ")))
        """
    }

    public static func formatCeilingsReport(_ ceilings: RooflineCeilings, cachePath: String? = nil) -> String {
        let cores = ceilings.gpuCoreCount.map { "\($0) GPU cores" } ?? "unknown cores"
        let dramMB = ceilings.dramWorkingSetBytes / (1024 * 1024)
        let slcLine: String = if let slc = ceilings.slcBandwidthGBs, let slcB = ceilings.slcWorkingSetBytes {
            String(format: "  SLC/L2 Read (%d MB):      %7.1f GB/s", slcB / (1024 * 1024), slc)
        } else {
            "  SLC/L2 Read:              unavailable"
        }
        let tgLine: String
        if let clean = ceilings.threadgroupBandwidthGBs {
            if let conflict = ceilings.threadgroupConflictBandwidthGBs {
                let ratio = clean / max(conflict, 1e-6)
                tgLine = String(format: "  Threadgroup Memory:       %7.1f GB/s (bank-conflict strided: %.1f GB/s, %.2fx penalty)", clean, conflict, ratio)
            } else {
                tgLine = String(format: "  Threadgroup Memory:       %7.1f GB/s", clean)
            }
        } else {
            tgLine = "  Threadgroup Memory:       unavailable"
        }
        let bf16Line: String
        if let bf16 = ceilings.bf16TFLOPs {
            bf16Line = String(format: "  BF16 FMA:                 %7.2f TFLOP/s  (ridge: %.1f FLOP/B)", bf16, ceilings.ridgePoint(for: .bf16))
        } else if ceilings.bf16Supported {
            bf16Line = "  BF16 FMA:                 unavailable (benchmark failed on Apple9+ GPU)"
        } else {
            bf16Line = "  BF16 FMA:                 unavailable (requires Apple9 / M3+ native BF16 ALU)"
        }
        let mma16Line = ceilings.mmaFP16TFLOPs.map {
            String(format: "  simdgroup_matrix FP16:    %7.2f TFLOP/s  (ridge: %.1f FLOP/B)", $0, ceilings.ridgePoint(for: .simdgroupMatrixFP16))
        } ?? "  simdgroup_matrix FP16:    unavailable"
        let mma32Line = ceilings.mmaFP32TFLOPs.map {
            String(format: "  simdgroup_matrix FP32:    %7.2f TFLOP/s  (ridge: %.1f FLOP/B)", $0, ceilings.ridgePoint(for: .simdgroupMatrixFP32))
        } ?? "  simdgroup_matrix FP32:    unavailable"

        var lines: [String] = [
            "agxprof v\(AgxCore.version) — \(ceilings.deviceName) (\(cores) | \(ceilings.architectureName))",
            "",
            "Memory Ceilings (DRAM working set: \(dramMB) MB):",
            String(format: "  DRAM Read:                %7.1f GB/s", ceilings.dramReadGBs),
            String(format: "  DRAM Write:               %7.1f GB/s", ceilings.dramWriteGBs),
            String(format: "  DRAM Copy:                %7.1f GB/s", ceilings.dramCopyGBs),
            String(format: "  DRAM Triad:               %7.1f GB/s", ceilings.dramTriadGBs),
            slcLine,
            tgLine,
            "",
            "Compute Ceilings (Burst):",
            String(format: "  FP32 FMA:                 %7.2f TFLOP/s  (ridge: %.1f FLOP/B)", ceilings.fp32TFLOPs, ceilings.ridgePoint(for: .fp32)),
            String(format: "  FP16 FMA:                 %7.2f TFLOP/s  (ridge: %.1f FLOP/B)", ceilings.fp16TFLOPs, ceilings.ridgePoint(for: .fp16)),
            bf16Line,
            mma16Line,
            mma32Line,
        ]

        if let sus = ceilings.sustained {
            lines.append("")
            lines.append(String(format: "Sustained Ceilings (after %.1fs thermal soak):", sus.soakSeconds))
            lines.append(String(format: "  DRAM Copy (sustained):    %7.1f GB/s  (throttle: %.1f%%)", sus.dramCopyGBs, sus.dramThrottlePercent))
            lines.append(String(format: "  FP32 FMA (sustained):     %7.2f TFLOP/s", sus.fp32TFLOPs))
            lines.append(String(format: "  FP16 FMA (sustained):     %7.2f TFLOP/s  (throttle: %.1f%%)", sus.fp16TFLOPs, sus.computeThrottlePercent))
        }

        if let path = cachePath {
            lines.append("")
            lines.append("Calibration cache: \(path)")
        }

        return lines.joined(separator: "\n")
    }

    public static func formatAIRSummary(_ analysis: AIRKernelAnalysis, reflection: PipelineReflectionInfo? = nil, maxTGMemBytes: Int = 32_768) -> String {
        let i = analysis.instructions
        let m = analysis.memory
        let ai = String(format: "%.2f", analysis.staticArithmeticIntensity)
        let spillNote = m.hasSpillRisk
            ? "YES (\(m.privateStackAllocas) allocas, \(m.privateStackBytes) B, \(m.privateStackLoads) ld / \(m.privateStackStores) st)"
            : "none"

        var lines: [String] = [
            "Kernel: \(analysis.name) (\(analysis.totalIRInstructions) AIR instructions, \(i.basicBlocks) blocks, \(i.branches) branches, \(i.detectedLoops) loops)",
            "  FP Ops:        FP32(\(i.fp32FMA) FMA, \(i.fp32ALU) ALU) | FP16(\(i.fp16FMA) FMA, \(i.fp16ALU) ALU) | BF16(\(i.bf16FMA) FMA, \(i.bf16ALU) ALU) | div=\(i.fpDivRem)",
            "  Matrix/SFU:    \(i.simdgroupMMA) simdgroup_mma | \(i.specialFunctions) SFU | \(i.integerOps) INT | \(i.conversions) conv",
            "  Memory Ops:    device \(m.deviceLoads) ld / \(m.deviceStores) st | tg \(m.threadgroupLoads) ld / \(m.threadgroupStores) st | const \(m.constantLoads) ld | sg_mat \(m.simdgroupMatrixLoads) ld / \(m.simdgroupMatrixStores) st",
            "  Sync/Atomics:  \(i.threadgroupBarriers) wg_barrier | \(i.simdgroupBarriers) sg_barrier | \(i.atomics) atomic",
            "  Stack Spills:  \(spillNote)",
            "  Static AI:     \(ai) FLOP/B (est. \(Int(i.estimatedStaticFLOPs)) FLOPs / \(m.estimatedDeviceBytes) B; \(analysis.staticArithmeticIntensityNote))",
        ]

        if let refl = reflection {
            let tgKB = String(format: "%.1f KB", Double(refl.staticThreadgroupMemoryLength) / 1024.0)
            let occ = RooflineModel.estimateOccupancy(
                threadsPerThreadgroup: min(256, refl.maxTotalThreadsPerThreadgroup),
                maxTotalThreadsPerThreadgroup: refl.maxTotalThreadsPerThreadgroup,
                threadExecutionWidth: refl.threadExecutionWidth,
                staticThreadgroupMemoryBytes: refl.staticThreadgroupMemoryLength,
                maxThreadgroupMemoryBytes: maxTGMemBytes
            )
            lines.append("  Pipeline:      maxTG=\(refl.maxTotalThreadsPerThreadgroup) | simdWidth=\(refl.threadExecutionWidth) | staticTGMem=\(tgKB) | estOccupancy=\(String(format: "%.0f%%", occ.theoreticalOccupancyPercent)) (\(occ.limitingFactor))")
            if !refl.bufferBindings.isEmpty {
                lines.append("  Bindings (\(refl.bufferBindings.count)):")
                for b in refl.bufferBindings {
                    let membersStr = b.structMembers.isEmpty
                        ? ""
                        : " { " + b.structMembers.map { "\($0.name):\($0.dataType)@\($0.offset)" }.joined(separator: ", ") + " }"
                    lines.append("    buffer[\(b.index)] \(b.name): \(b.addressSpace) \(b.dataType) (\(b.access), size=\(b.dataSize)B, align=\(b.alignment)B)\(membersStr)")
                }
            }
        } else if !analysis.metadataArguments.isEmpty {
            let bufArgs = analysis.metadataArguments.filter { $0.kind == "buffer" || $0.kind == "threadgroup" }
            if !bufArgs.isEmpty {
                lines.append("  AIR Metadata Bindings (\(bufArgs.count)):")
                for arg in bufArgs {
                    let loc = arg.locationIndex.map { "[\($0)]" } ?? "[\(arg.argIndex)]"
                    let unusedTag = arg.isUnused ? " [UNUSED]" : ""
                    lines.append("    \(arg.kind)\(loc) \(arg.argName ?? "arg\(arg.argIndex)"): \(arg.typeName ?? "?") (\(arg.access ?? "?"), addrspace=\(arg.addressSpace ?? 0))\(unusedTag)")
                }
            }
        }

        return lines.joined(separator: "\n")
    }

    public static func formatProfileReport(_ report: ProfileReport) -> String {
        let cores = report.device.gpuCoreCount.map { "\($0) GPU cores" } ?? ""
        let c = report.ceilings
        let r = report.roofline
        let t = report.timing
        let occ = report.occupancy

        var lines: [String] = []
        lines.append(String(
            format: "agxprof v%@ — %@ (%@ | Ceilings: %.0f GB/s DRAM, %.1f TFLOP/s %@)",
            AgxCore.version, report.device.name, cores, c.peakDRAMGBs, c.peakTFLOPs(for: r.precision), r.precision.displayName
        ))
        lines.append("")
        lines.append("Kernel: \(report.kernelName)  |  Dispatch (\(report.dispatchMode.rawValue)): \(report.dispatchDimensions.label)  |  TG: \(report.threadgroupSize.label) (\(occ.simdgroupsPerThreadgroup) simdgroups)")
        lines.append(String(
            format: "  GPU Time (median %d runs):  %.3f ms   (min: %.3f | p5: %.3f | p95: %.3f | CV: %.1f%%)",
            t.samples, t.medianMs, t.minMs, t.p5Ms, t.p95Ms, t.cvPercent
        ))
        lines.append(String(
            format: "  CPU Schedule Overhead:       %.3f ms   (timer: %@)",
            t.cpuScheduleOverheadMs, t.timingSource
        ))
        lines.append(String(
            format: "  Achieved Bandwidth:          %.1f GB/s  (%.1f%% of DRAM ceiling)  [%@]",
            r.achievedBandwidthGBs, r.dramUtilizationPercent, r.bytesSource
        ))
        lines.append(String(
            format: "  Achieved Compute:            %.2f TFLOP/s (%.1f%% of %@ ceiling) [%@]",
            r.achievedTFLOPs, r.computeUtilizationPercent, r.precision.displayName, r.flopsSource
        ))
        lines.append(String(
            format: "  Classification:              %@  (AI: %.2f FLOP/B | ridge: %.1f FLOP/B | eff: %.1f%%)",
            r.bottleneck.rawValue, r.arithmeticIntensity, r.ridgePoint, r.rooflineEfficiencyPercent
        ))
        lines.append(String(
            format: "  Occupancy & TG Memory:       %.0f%% theoretical (%d TGs/core) | %.1f KB / %d KB TG mem | maxTG=%d",
            occ.theoreticalOccupancyPercent,
            occ.concurrentThreadgroupsPerCoreLimit,
            Double(occ.totalThreadgroupMemoryBytes) / 1024.0,
            occ.maxThreadgroupMemoryBytes / 1024,
            occ.maxTotalThreadsPerThreadgroup
        ))

        if let air = report.air {
            let i = air.instructions
            let m = air.memory
            lines.append(
                "  AIR Static Summary:          \(i.fpFMA) FMA / \(i.simdgroupMMA) MMA / \(m.deviceLoads) dev_ld / \(m.deviceStores) dev_st / \(i.threadgroupBarriers) barriers / spills: \(m.hasSpillRisk ? "YES (\(m.privateStackBytes)B)" : "none")"
            )
        }

        lines.append("")
        lines.append(RooflinePlotter.renderASCII(ceilings: c, assessment: r, kernelName: report.kernelName))

        if let sweep = report.sweep, !sweep.isEmpty {
            lines.append("")
            lines.append("Threadgroup Sweep (ranked by median GPU time):")
            lines.append("  TG Size       Median (ms)   p95 (ms)   BW (GB/s)   Compute (T)   Occupancy   Speedup")
            lines.append("  " + String(repeating: "-", count: 84))
            for (idx, entry) in sweep.enumerated() {
                let marker = idx == 0 ? "*" : " "
                let paddedTG = entry.label.padding(toLength: 11, withPad: " ", startingAt: 0)
                lines.append(String(
                    format: "%@ %@   %10.3f   %8.3f   %9.1f   %11.2f   %8.0f%%   %6.2fx",
                    marker,
                    paddedTG,
                    entry.medianMs,
                    entry.p95Ms,
                    entry.achievedBandwidthGBs,
                    entry.achievedTFLOPs,
                    entry.theoreticalOccupancyPercent,
                    entry.speedupVsBaseline
                ))
            }
        }

        if !report.hints.isEmpty {
            lines.append("")
            lines.append("Optimization Hints:")
            for hint in report.hints {
                lines.append("  - \(hint)")
            }
        }

        return lines.joined(separator: "\n")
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
