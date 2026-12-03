import Foundation

public enum ComputePrecision: String, Codable, Sendable, CaseIterable {
    case fp32
    case fp16
    case bf16
    case simdgroupMatrixFP16 = "mma_fp16"
    case simdgroupMatrixFP32 = "mma_fp32"

    public var displayName: String {
        switch self {
        case .fp32: return "FP32"
        case .fp16: return "FP16"
        case .bf16: return "BF16"
        case .simdgroupMatrixFP16: return "MMA FP16"
        case .simdgroupMatrixFP32: return "MMA FP32"
        }
    }
}

public enum BottleneckKind: String, Codable, Sendable, Equatable {
    case dramBound = "DRAM-BOUND"
    case slcBound = "SLC-BOUND"
    case aluBound = "ALU-BOUND"
    case matrixBound = "MATRIX-BOUND"
    case occupancyLimited = "OCCUPANCY-LIMITED"
    case launchOverheadBound = "LAUNCH-OVERHEAD-BOUND"
    case syncBound = "SYNC-BOUND"
}

public struct SustainedCeilings: Codable, Sendable, Equatable {
    public let soakSeconds: Double
    public let dramCopyGBs: Double
    public let fp32TFLOPs: Double
    public let fp16TFLOPs: Double
    public let dramThrottlePercent: Double
    public let computeThrottlePercent: Double

    public init(
        soakSeconds: Double,
        dramCopyGBs: Double,
        fp32TFLOPs: Double,
        fp16TFLOPs: Double,
        dramThrottlePercent: Double,
        computeThrottlePercent: Double
    ) {
        self.soakSeconds = soakSeconds
        self.dramCopyGBs = dramCopyGBs
        self.fp32TFLOPs = fp32TFLOPs
        self.fp16TFLOPs = fp16TFLOPs
        self.dramThrottlePercent = dramThrottlePercent
        self.computeThrottlePercent = computeThrottlePercent
    }
}

public struct RooflineCeilings: Codable, Sendable, Equatable {
    public let deviceName: String
    public let architectureName: String
    public let gpuCoreCount: Int?
    public let dramWorkingSetBytes: Int
    public let dramReadGBs: Double
    public let dramWriteGBs: Double
    public let dramCopyGBs: Double
    public let dramTriadGBs: Double
    public let slcWorkingSetBytes: Int?
    public let slcBandwidthGBs: Double?
    public let threadgroupBandwidthGBs: Double?
    public let threadgroupConflictBandwidthGBs: Double?
    public let fp32TFLOPs: Double
    public let fp16TFLOPs: Double
    public let bf16TFLOPs: Double?
    public let bf16Supported: Bool
    public let mmaFP16TFLOPs: Double?
    public let mmaFP32TFLOPs: Double?
    public let sustained: SustainedCeilings?
    public let measuredAt: Date

    public init(
        deviceName: String,
        architectureName: String = "unknown",
        gpuCoreCount: Int?,
        dramWorkingSetBytes: Int = 256 * 1024 * 1024,
        dramReadGBs: Double,
        dramWriteGBs: Double,
        dramCopyGBs: Double,
        dramTriadGBs: Double = 0,
        slcWorkingSetBytes: Int? = nil,
        slcBandwidthGBs: Double? = nil,
        threadgroupBandwidthGBs: Double? = nil,
        threadgroupConflictBandwidthGBs: Double? = nil,
        fp32TFLOPs: Double,
        fp16TFLOPs: Double,
        bf16TFLOPs: Double? = nil,
        bf16Supported: Bool = false,
        mmaFP16TFLOPs: Double? = nil,
        mmaFP32TFLOPs: Double? = nil,
        sustained: SustainedCeilings? = nil,
        measuredAt: Date = Date()
    ) {
        self.deviceName = deviceName
        self.architectureName = architectureName
        self.gpuCoreCount = gpuCoreCount
        self.dramWorkingSetBytes = dramWorkingSetBytes
        self.dramReadGBs = dramReadGBs
        self.dramWriteGBs = dramWriteGBs
        self.dramCopyGBs = dramCopyGBs
        self.dramTriadGBs = dramTriadGBs > 0 ? dramTriadGBs : dramCopyGBs
        self.slcWorkingSetBytes = slcWorkingSetBytes
        self.slcBandwidthGBs = slcBandwidthGBs
        self.threadgroupBandwidthGBs = threadgroupBandwidthGBs
        self.threadgroupConflictBandwidthGBs = threadgroupConflictBandwidthGBs
        self.fp32TFLOPs = fp32TFLOPs
        self.fp16TFLOPs = fp16TFLOPs
        self.bf16TFLOPs = bf16TFLOPs
        self.bf16Supported = bf16Supported
        self.mmaFP16TFLOPs = mmaFP16TFLOPs
        self.mmaFP32TFLOPs = mmaFP32TFLOPs
        self.sustained = sustained
        self.measuredAt = measuredAt
    }

    public var peakDRAMGBs: Double {
        max(dramReadGBs, dramWriteGBs, dramCopyGBs, dramTriadGBs)
    }

    public func peakTFLOPs(for precision: ComputePrecision) -> Double {
        switch precision {
        case .fp32:
            return fp32TFLOPs
        case .fp16:
            return fp16TFLOPs
        case .bf16:
            return bf16TFLOPs ?? fp16TFLOPs
        case .simdgroupMatrixFP16:
            return mmaFP16TFLOPs ?? fp16TFLOPs
        case .simdgroupMatrixFP32:
            return mmaFP32TFLOPs ?? fp32TFLOPs
        }
    }

    /// Ridge point in FLOP/byte = (TFLOP/s * 1000) / (GB/s).
    public func ridgePoint(for precision: ComputePrecision) -> Double {
        guard peakDRAMGBs > 0 else { return 0 }
        return (peakTFLOPs(for: precision) * 1000.0) / peakDRAMGBs
    }

    /// SLC ridge point in FLOP/byte if SLC bandwidth was measured.
    public func slcRidgePoint(for precision: ComputePrecision) -> Double? {
        guard let slc = slcBandwidthGBs, slc > 0 else { return nil }
        return (peakTFLOPs(for: precision) * 1000.0) / slc
    }

    /// Theoretical roofline ceiling in TFLOP/s at a given arithmetic intensity (FLOP/byte).
    public func ceilingTFLOPs(atArithmeticIntensity ai: Double, precision: ComputePrecision, useSLC: Bool = false) -> Double {
        let bw = useSLC ? (slcBandwidthGBs ?? peakDRAMGBs) : peakDRAMGBs
        let memRoof = (bw * ai) / 1000.0
        return min(peakTFLOPs(for: precision), memRoof)
    }
}

public struct RooflineAssessment: Codable, Sendable, Equatable {
    public let precision: ComputePrecision
    public let arithmeticIntensity: Double
    public let achievedBandwidthGBs: Double
    public let achievedTFLOPs: Double
    public let ridgePoint: Double
    public let dramUtilizationPercent: Double
    public let slcUtilizationPercent: Double?
    public let computeUtilizationPercent: Double
    public let rooflineEfficiencyPercent: Double
    public let bottleneck: BottleneckKind
    public let bytesSource: String
    public let flopsSource: String

    public init(
        precision: ComputePrecision,
        arithmeticIntensity: Double,
        achievedBandwidthGBs: Double,
        achievedTFLOPs: Double,
        ridgePoint: Double,
        dramUtilizationPercent: Double,
        slcUtilizationPercent: Double?,
        computeUtilizationPercent: Double,
        rooflineEfficiencyPercent: Double,
        bottleneck: BottleneckKind,
        bytesSource: String = "explicit",
        flopsSource: String = "explicit"
    ) {
        self.precision = precision
        self.arithmeticIntensity = arithmeticIntensity
        self.achievedBandwidthGBs = achievedBandwidthGBs
        self.achievedTFLOPs = achievedTFLOPs
        self.ridgePoint = ridgePoint
        self.dramUtilizationPercent = dramUtilizationPercent
        self.slcUtilizationPercent = slcUtilizationPercent
        self.computeUtilizationPercent = computeUtilizationPercent
        self.rooflineEfficiencyPercent = rooflineEfficiencyPercent
        self.bottleneck = bottleneck
        self.bytesSource = bytesSource
        self.flopsSource = flopsSource
    }
}

public struct OccupancyEstimate: Codable, Sendable, Equatable {
    public let threadsPerThreadgroup: Int
    public let maxTotalThreadsPerThreadgroup: Int
    public let threadExecutionWidth: Int
    public let totalThreadgroupMemoryBytes: Int
    public let maxThreadgroupMemoryBytes: Int
    public let concurrentThreadgroupsPerCoreLimit: Int
    public let theoreticalOccupancyPercent: Double
    public let simdgroupsPerThreadgroup: Int
    public let limitingFactor: String

    public init(
        threadsPerThreadgroup: Int,
        maxTotalThreadsPerThreadgroup: Int,
        threadExecutionWidth: Int,
        totalThreadgroupMemoryBytes: Int,
        maxThreadgroupMemoryBytes: Int,
        concurrentThreadgroupsPerCoreLimit: Int,
        theoreticalOccupancyPercent: Double,
        simdgroupsPerThreadgroup: Int,
        limitingFactor: String
    ) {
        self.threadsPerThreadgroup = threadsPerThreadgroup
        self.maxTotalThreadsPerThreadgroup = maxTotalThreadsPerThreadgroup
        self.threadExecutionWidth = threadExecutionWidth
        self.totalThreadgroupMemoryBytes = totalThreadgroupMemoryBytes
        self.maxThreadgroupMemoryBytes = maxThreadgroupMemoryBytes
        self.concurrentThreadgroupsPerCoreLimit = concurrentThreadgroupsPerCoreLimit
        self.theoreticalOccupancyPercent = theoreticalOccupancyPercent
        self.simdgroupsPerThreadgroup = simdgroupsPerThreadgroup
        self.limitingFactor = limitingFactor
    }
}

public enum RooflineModel {
    public static func evaluate(
        flops: Double,
        bytes: Double,
        durationSeconds: Double,
        ceilings: RooflineCeilings,
        precision: ComputePrecision,
        cpuScheduleOverheadMs: Double = 0,
        occupancy: OccupancyEstimate? = nil,
        air: AIRKernelAnalysis? = nil,
        workingSetBytes: Int? = nil,
        bytesSource: String = "explicit",
        flopsSource: String = "explicit"
    ) -> RooflineAssessment {
        let ai = bytes > 0 ? (flops / bytes) : 0
        let achievedBW = durationSeconds > 0 ? (bytes / durationSeconds) / 1e9 : 0
        let achievedTFLOPs = durationSeconds > 0 ? (flops / durationSeconds) / 1e12 : 0
        let ridge = ceilings.ridgePoint(for: precision)
        let peakBW = ceilings.peakDRAMGBs
        let peakComp = ceilings.peakTFLOPs(for: precision)
        let dramUtil = peakBW > 0 ? (achievedBW / peakBW) * 100.0 : 0
        let slcUtil: Double? = ceilings.slcBandwidthGBs.flatMap { slc in
            slc > 0 ? (achievedBW / slc) * 100.0 : nil
        }
        let compUtil = peakComp > 0 ? (achievedTFLOPs / peakComp) * 100.0 : 0
        let inSLCBand = achievedBW > peakBW * 1.05
        let localRoof = ceilings.ceilingTFLOPs(atArithmeticIntensity: ai, precision: precision, useSLC: inSLCBand)
        let eff = localRoof > 0 ? min(100.0, (achievedTFLOPs / localRoof) * 100.0) : 0

        let gpuMs = durationSeconds * 1000.0
        let barrierCount = (air?.instructions.threadgroupBarriers ?? 0) + (air?.instructions.simdgroupBarriers ?? 0)
        let totalIR = max(1, air?.totalIRInstructions ?? 100)
        let barrierDensity = Double(barrierCount) / Double(totalIR)
        let hasSpills = air?.memory.hasSpillRisk ?? false
        let lowOccupancy = (occupancy?.theoreticalOccupancyPercent ?? 100.0) < 60.0
            || (occupancy?.maxTotalThreadsPerThreadgroup ?? 1024) < 512

        let bottleneck: BottleneckKind
        if gpuMs < 0.035 || (gpuMs > 0 && cpuScheduleOverheadMs / gpuMs >= 0.40 && dramUtil < 25.0 && compUtil < 25.0) {
            bottleneck = .launchOverheadBound
        } else if inSLCBand {
            if let slcRidge = ceilings.slcRidgePoint(for: precision), ai >= slcRidge {
                bottleneck = (precision == .simdgroupMatrixFP16 || precision == .simdgroupMatrixFP32)
                    ? .matrixBound : .aluBound
            } else {
                bottleneck = .slcBound
            }
        } else if dramUtil < 25.0 && compUtil < 25.0 {
            if barrierCount >= 2 && barrierDensity >= 0.04 {
                bottleneck = .syncBound
            } else if lowOccupancy || hasSpills {
                bottleneck = .occupancyLimited
            } else if let ws = workingSetBytes, let slcWS = ceilings.slcWorkingSetBytes, ws <= slcWS, ai < ridge {
                bottleneck = .slcBound
            } else if ai < ridge {
                bottleneck = .dramBound
            } else {
                bottleneck = (precision == .simdgroupMatrixFP16 || precision == .simdgroupMatrixFP32)
                    ? .matrixBound : .aluBound
            }
        } else if ai < ridge {
            bottleneck = .dramBound
        } else {
            bottleneck = (precision == .simdgroupMatrixFP16 || precision == .simdgroupMatrixFP32)
                ? .matrixBound : .aluBound
        }

        return RooflineAssessment(
            precision: precision,
            arithmeticIntensity: ai,
            achievedBandwidthGBs: achievedBW,
            achievedTFLOPs: achievedTFLOPs,
            ridgePoint: ridge,
            dramUtilizationPercent: dramUtil,
            slcUtilizationPercent: slcUtil,
            computeUtilizationPercent: compUtil,
            rooflineEfficiencyPercent: eff,
            bottleneck: bottleneck,
            bytesSource: bytesSource,
            flopsSource: flopsSource
        )
    }

    public static func estimateOccupancy(
        threadsPerThreadgroup: Int,
        maxTotalThreadsPerThreadgroup: Int,
        threadExecutionWidth: Int,
        staticThreadgroupMemoryBytes: Int,
        dynamicThreadgroupMemoryBytes: Int = 0,
        maxThreadgroupMemoryBytes: Int
    ) -> OccupancyEstimate {
        let totalTG = staticThreadgroupMemoryBytes + dynamicThreadgroupMemoryBytes
        let simdWidth = max(1, threadExecutionWidth)
        let tgThreads = max(1, threadsPerThreadgroup)
        let simdgroups = (tgThreads + simdWidth - 1) / simdWidth

        // Apple GPUs have a per-core thread budget of ~1024 active threads across concurrent TGs
        // and a 32 KB threadgroup memory pool shared by resident threadgroups on the core.
        let coreMaxThreads = 1024
        let regLimitedThreads = min(coreMaxThreads, max(maxTotalThreadsPerThreadgroup, tgThreads))
        let maxTGsByRegisters = max(1, regLimitedThreads / tgThreads)

        let maxTGsByTGMem: Int
        if totalTG > 0 && maxThreadgroupMemoryBytes > 0 {
            maxTGsByTGMem = max(1, maxThreadgroupMemoryBytes / totalTG)
        } else {
            maxTGsByTGMem = Int.max
        }

        let concurrentTGs = min(maxTGsByRegisters, maxTGsByTGMem)
        let activeThreadsPerCore = min(coreMaxThreads, concurrentTGs * tgThreads)
        let occupancyPct = min(100.0, (Double(activeThreadsPerCore) / Double(coreMaxThreads)) * 100.0)

        let limitingFactor: String
        if maxTGsByTGMem < maxTGsByRegisters && totalTG > 0 {
            limitingFactor = "threadgroup memory (\(String(format: "%.1f", Double(totalTG) / 1024.0)) KB / \(maxThreadgroupMemoryBytes / 1024) KB)"
        } else if maxTotalThreadsPerThreadgroup < coreMaxThreads {
            limitingFactor = "register pressure (maxTotalThreadsPerThreadgroup=\(maxTotalThreadsPerThreadgroup))"
        } else if tgThreads % simdWidth != 0 {
            limitingFactor = "partial simdgroup (\(tgThreads) not a multiple of \(simdWidth))"
        } else {
            limitingFactor = "none (full theoretical occupancy)"
        }

        return OccupancyEstimate(
            threadsPerThreadgroup: tgThreads,
            maxTotalThreadsPerThreadgroup: maxTotalThreadsPerThreadgroup,
            threadExecutionWidth: simdWidth,
            totalThreadgroupMemoryBytes: totalTG,
            maxThreadgroupMemoryBytes: maxThreadgroupMemoryBytes,
            concurrentThreadgroupsPerCoreLimit: concurrentTGs,
            theoreticalOccupancyPercent: occupancyPct,
            simdgroupsPerThreadgroup: simdgroups,
            limitingFactor: limitingFactor
        )
    }

    public static func generateHints(
        assessment: RooflineAssessment,
        occupancy: OccupancyEstimate,
        air: AIRKernelAnalysis?,
        timing: TimingSummary,
        sweep: [ThreadgroupSweepEntry]? = nil
    ) -> [String] {
        var hints: [String] = []

        switch assessment.bottleneck {
        case .dramBound:
            hints.append(String(
                format: "Kernel is DRAM-BOUND (AI=%.2f FLOP/B < ridge %.1f FLOP/B, %.1f%% of DRAM ceiling). Fuse elementwise ops, use FP16/BF16 storage, or tile into threadgroup memory to increase data reuse.",
                assessment.arithmeticIntensity, assessment.ridgePoint, assessment.dramUtilizationPercent
            ))
        case .slcBound:
            hints.append(String(
                format: "Kernel is SLC-BOUND (achieved %.1f GB/s, exceeding DRAM ceiling). Improve threadgroup-memory tiling or register blocking to keep operands inside the core.",
                assessment.achievedBandwidthGBs
            ))
        case .aluBound:
            hints.append(String(
                format: "Kernel is ALU-BOUND (%.1f%% of %@ ceiling). Consider FP16 packed math (`half4`), `simdgroup_matrix` instructions, or reducing special-function (SFU) density.",
                assessment.computeUtilizationPercent, assessment.precision.displayName
            ))
        case .matrixBound:
            hints.append(String(
                format: "Kernel is MATRIX-BOUND (%.1f%% of %@ ceiling). Double-buffer threadgroup loads and unroll K-dimension `simdgroup_multiply_accumulate` chains to hide load latency.",
                assessment.computeUtilizationPercent, assessment.precision.displayName
            ))
        case .occupancyLimited:
            if let air = air, air.memory.hasSpillRisk {
                hints.append("Kernel is OCCUPANCY-LIMITED due to thread-private register/stack spills in LLVM AIR. Eliminate dynamic indexing into local arrays or move scratch state to threadgroup memory.")
            } else {
                hints.append(String(
                    format: "Kernel is OCCUPANCY-LIMITED (%.0f%% theoretical occupancy, limited by %@). Reduce live registers or threadgroup tile size to fit more resident simdgroups per GPU core.",
                    occupancy.theoreticalOccupancyPercent, occupancy.limitingFactor
                ))
            }
        case .launchOverheadBound:
            hints.append(String(
                format: "Kernel is LAUNCH-OVERHEAD-BOUND (GPU time %.3f ms, CPU schedule overhead %.3f ms). Fuse small kernels into a single pass or batch work across larger grids.",
                timing.medianMs, timing.cpuScheduleOverheadMs
            ))
        case .syncBound:
            let barriers = (air?.instructions.threadgroupBarriers ?? 0) + (air?.instructions.simdgroupBarriers ?? 0)
            hints.append("Kernel is SYNC-BOUND (\(barriers) barriers in AIR with low ALU/DRAM utilization). Replace `threadgroup_barrier` with `simdgroup_barrier` or `simd_shuffle` where data stays within 32 lanes.")
        }

        if occupancy.totalThreadgroupMemoryBytes > 16_384 {
            let curKB = Double(occupancy.totalThreadgroupMemoryBytes) / 1024.0
            let halfKB = curKB / 2.0
            hints.append(String(
                format: "Threadgroup memory is %.1f KB (caps resident TGs/core to %d). Shrinking tile to <= %.1f KB doubles concurrent threadgroups per core.",
                curKB, occupancy.concurrentThreadgroupsPerCoreLimit, min(16.0, halfKB)
            ))
        }

        if occupancy.threadsPerThreadgroup % occupancy.threadExecutionWidth != 0 {
            hints.append("Threadgroup size \(occupancy.threadsPerThreadgroup) is not a multiple of simdgroup width (\(occupancy.threadExecutionWidth)), wasting inactive lanes.")
        }

        if let air = air {
            if air.memory.hasSpillRisk {
                hints.append("LLVM AIR contains \(air.memory.privateStackAllocas) stack `alloca` (\(air.memory.privateStackBytes) B, \(air.memory.privateStackLoads) ld / \(air.memory.privateStackStores) st) — dynamic indexing of thread-private arrays forces register spills to device stack memory.")
            }
            if air.instructions.specialFunctions >= 3 {
                hints.append("High special-function (SFU) count (\(air.instructions.specialFunctions) ops) in AIR; ensure `-ffast-math` / `fast::` intrinsics are used or replace `exp`/`rsqrt` with polynomial approximations where precision allows.")
            }
            if air.instructions.fpDivRem >= 2 {
                hints.append("AIR contains \(air.instructions.fpDivRem) floating-point divisions (`fdiv`). Precompute reciprocals or multiply by `1.0 / d` outside inner loops.")
            }
        }

        if timing.cvPercent > 10.0 {
            hints.append(String(format: "High timing jitter detected (CV = %.1f%%). Close background GPU workloads or increase `--warmup` / `--iters`.", timing.cvPercent))
        }

        if let sweep = sweep, sweep.count >= 2, let best = sweep.first {
            // Check for a cliff where a larger TG size regresses significantly relative to best
            if let cliff = sweep.first(where: { $0.totalThreads > best.totalThreads && $0.medianMs > best.medianMs * 1.15 }) {
                let regressionPct = ((cliff.medianMs - best.medianMs) / best.medianMs) * 100.0
                hints.append(String(
                    format: "Sweep optimum: TG=%@ (%.3f ms) vs TG=%@ (%.3f ms, +%.1f%% slower — likely register pressure or occupancy cliff).",
                    best.label, best.medianMs, cliff.label, cliff.medianMs, regressionPct
                ))
            } else if let worst = sweep.last, worst.label != best.label {
                let speedup = worst.medianMs / max(best.medianMs, 1e-9)
                hints.append(String(
                    format: "Sweep optimum: TG=%@ (%.3f ms, %.2fx faster than TG=%@ at %.3f ms).",
                    best.label, best.medianMs, speedup, worst.label, worst.medianMs
                ))
            }
        }

        return hints
    }
}

public struct ThreadgroupSweepEntry: Codable, Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let depth: Int
    public let medianMs: Double
    public let p95Ms: Double
    public let achievedBandwidthGBs: Double
    public let achievedTFLOPs: Double
    public let theoreticalOccupancyPercent: Double
    public let speedupVsBaseline: Double

    public var totalThreads: Int { width * height * depth }

    public var label: String {
        if depth > 1 {
            return "\(width)x\(height)x\(depth)"
        } else if height > 1 {
            return "\(width)x\(height)"
        }
        return "\(width)"
    }

    public init(
        width: Int,
        height: Int,
        depth: Int,
        medianMs: Double,
        p95Ms: Double,
        achievedBandwidthGBs: Double,
        achievedTFLOPs: Double,
        theoreticalOccupancyPercent: Double,
        speedupVsBaseline: Double
    ) {
        self.width = width
        self.height = height
        self.depth = depth
        self.medianMs = medianMs
        self.p95Ms = p95Ms
        self.achievedBandwidthGBs = achievedBandwidthGBs
        self.achievedTFLOPs = achievedTFLOPs
        self.theoreticalOccupancyPercent = theoreticalOccupancyPercent
        self.speedupVsBaseline = speedupVsBaseline
    }
}
