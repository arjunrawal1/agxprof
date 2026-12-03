import Foundation

public enum ComputePrecision: String, Codable, Sendable, CaseIterable {
    case fp32
    case fp16
    case bf16
    case simdgroupMatrixFP16 = "mma_fp16"
}

public enum BottleneckKind: String, Codable, Sendable, Equatable {
    case memoryBound = "memory-bound"
    case computeBound = "compute-bound"
    case balanced = "balanced"
    case latencyBound = "latency-bound"
}

public struct RooflineCeilings: Codable, Sendable, Equatable {
    public let deviceName: String
    public let gpuCoreCount: Int?
    public let dramReadGBs: Double
    public let dramWriteGBs: Double
    public let dramCopyGBs: Double
    public let slcBandwidthGBs: Double?
    public let threadgroupBandwidthGBs: Double?
    public let fp32TFLOPs: Double
    public let fp16TFLOPs: Double
    public let bf16TFLOPs: Double?
    public let mmaFP16TFLOPs: Double?
    public let measuredAt: Date

    public init(
        deviceName: String,
        gpuCoreCount: Int?,
        dramReadGBs: Double,
        dramWriteGBs: Double,
        dramCopyGBs: Double,
        slcBandwidthGBs: Double? = nil,
        threadgroupBandwidthGBs: Double? = nil,
        fp32TFLOPs: Double,
        fp16TFLOPs: Double,
        bf16TFLOPs: Double? = nil,
        mmaFP16TFLOPs: Double? = nil,
        measuredAt: Date = Date()
    ) {
        self.deviceName = deviceName
        self.gpuCoreCount = gpuCoreCount
        self.dramReadGBs = dramReadGBs
        self.dramWriteGBs = dramWriteGBs
        self.dramCopyGBs = dramCopyGBs
        self.slcBandwidthGBs = slcBandwidthGBs
        self.threadgroupBandwidthGBs = threadgroupBandwidthGBs
        self.fp32TFLOPs = fp32TFLOPs
        self.fp16TFLOPs = fp16TFLOPs
        self.bf16TFLOPs = bf16TFLOPs
        self.mmaFP16TFLOPs = mmaFP16TFLOPs
        self.measuredAt = measuredAt
    }

    /// Peak effective DRAM bandwidth in GB/s.
    public var peakDRAMGBs: Double {
        max(dramReadGBs, dramWriteGBs, dramCopyGBs)
    }

    /// Peak compute ceiling in TFLOP/s for the requested precision.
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
        }
    }

    /// Ridge point in FLOP/byte = (TFLOP/s * 1000) / (GB/s).
    public func ridgePoint(for precision: ComputePrecision) -> Double {
        guard peakDRAMGBs > 0 else { return 0 }
        return (peakTFLOPs(for: precision) * 1000.0) / peakDRAMGBs
    }

    /// Theoretical roofline ceiling in TFLOP/s at a given arithmetic intensity (FLOP/byte).
    public func ceilingTFLOPs(atArithmeticIntensity ai: Double, precision: ComputePrecision) -> Double {
        let memRoof = (peakDRAMGBs * ai) / 1000.0
        return min(peakTFLOPs(for: precision), memRoof)
    }
}

public struct RooflineAssessment: Codable, Sendable, Equatable {
    public let arithmeticIntensity: Double
    public let achievedBandwidthGBs: Double
    public let achievedTFLOPs: Double
    public let ridgePoint: Double
    public let dramUtilizationPercent: Double
    public let computeUtilizationPercent: Double
    public let rooflineEfficiencyPercent: Double
    public let bottleneck: BottleneckKind

    public init(
        arithmeticIntensity: Double,
        achievedBandwidthGBs: Double,
        achievedTFLOPs: Double,
        ridgePoint: Double,
        dramUtilizationPercent: Double,
        computeUtilizationPercent: Double,
        rooflineEfficiencyPercent: Double,
        bottleneck: BottleneckKind
    ) {
        self.arithmeticIntensity = arithmeticIntensity
        self.achievedBandwidthGBs = achievedBandwidthGBs
        self.achievedTFLOPs = achievedTFLOPs
        self.ridgePoint = ridgePoint
        self.dramUtilizationPercent = dramUtilizationPercent
        self.computeUtilizationPercent = computeUtilizationPercent
        self.rooflineEfficiencyPercent = rooflineEfficiencyPercent
        self.bottleneck = bottleneck
    }
}

public struct OccupancyEstimate: Codable, Sendable, Equatable {
    public let threadsPerThreadgroup: Int
    public let maxTotalThreadsPerThreadgroup: Int
    public let threadExecutionWidth: Int
    public let totalThreadgroupMemoryBytes: Int
    public let maxThreadgroupMemoryBytes: Int
    public let threadgroupMemoryLimitedFraction: Double
    public let simdgroupsPerThreadgroup: Int

    public init(
        threadsPerThreadgroup: Int,
        maxTotalThreadsPerThreadgroup: Int,
        threadExecutionWidth: Int,
        totalThreadgroupMemoryBytes: Int,
        maxThreadgroupMemoryBytes: Int,
        threadgroupMemoryLimitedFraction: Double,
        simdgroupsPerThreadgroup: Int
    ) {
        self.threadsPerThreadgroup = threadsPerThreadgroup
        self.maxTotalThreadsPerThreadgroup = maxTotalThreadsPerThreadgroup
        self.threadExecutionWidth = threadExecutionWidth
        self.totalThreadgroupMemoryBytes = totalThreadgroupMemoryBytes
        self.maxThreadgroupMemoryBytes = maxThreadgroupMemoryBytes
        self.threadgroupMemoryLimitedFraction = threadgroupMemoryLimitedFraction
        self.simdgroupsPerThreadgroup = simdgroupsPerThreadgroup
    }
}

public enum RooflineModel {
    public static func evaluate(
        flops: Double,
        bytes: Double,
        durationSeconds: Double,
        ceilings: RooflineCeilings,
        precision: ComputePrecision
    ) -> RooflineAssessment {
        let ai = bytes > 0 ? (flops / bytes) : 0
        let achievedBW = durationSeconds > 0 ? (bytes / durationSeconds) / 1e9 : 0
        let achievedTFLOPs = durationSeconds > 0 ? (flops / durationSeconds) / 1e12 : 0
        let ridge = ceilings.ridgePoint(for: precision)
        let peakBW = ceilings.peakDRAMGBs
        let peakComp = ceilings.peakTFLOPs(for: precision)
        let dramUtil = peakBW > 0 ? (achievedBW / peakBW) * 100.0 : 0
        let compUtil = peakComp > 0 ? (achievedTFLOPs / peakComp) * 100.0 : 0
        let localRoof = ceilings.ceilingTFLOPs(atArithmeticIntensity: ai, precision: precision)
        let eff = localRoof > 0 ? (achievedTFLOPs / localRoof) * 100.0 : 0

        let bottleneck: BottleneckKind
        if dramUtil < 20.0 && compUtil < 20.0 {
            bottleneck = .latencyBound
        } else if ai < ridge * 0.85 {
            bottleneck = .memoryBound
        } else if ai > ridge * 1.15 {
            bottleneck = .computeBound
        } else {
            bottleneck = .balanced
        }

        return RooflineAssessment(
            arithmeticIntensity: ai,
            achievedBandwidthGBs: achievedBW,
            achievedTFLOPs: achievedTFLOPs,
            ridgePoint: ridge,
            dramUtilizationPercent: dramUtil,
            computeUtilizationPercent: compUtil,
            rooflineEfficiencyPercent: eff,
            bottleneck: bottleneck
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
        let simdgroups = (threadsPerThreadgroup + simdWidth - 1) / simdWidth

        // Apple GPUs allocate threadgroup memory per core from a 32 KB (or device max) pool.
        // Multiple concurrent threadgroups share the pool; estimate the cap fraction.
        let tgFraction: Double
        if totalTG <= 0 || maxThreadgroupMemoryBytes <= 0 {
            tgFraction = 1.0
        } else {
            let maxConcurrentByTG = max(1, maxThreadgroupMemoryBytes / totalTG)
            let baselineTargetConcurrent = max(1, maxTotalThreadsPerThreadgroup / max(1, threadsPerThreadgroup))
            tgFraction = min(1.0, Double(maxConcurrentByTG) / Double(baselineTargetConcurrent))
        }

        return OccupancyEstimate(
            threadsPerThreadgroup: threadsPerThreadgroup,
            maxTotalThreadsPerThreadgroup: maxTotalThreadsPerThreadgroup,
            threadExecutionWidth: simdWidth,
            totalThreadgroupMemoryBytes: totalTG,
            maxThreadgroupMemoryBytes: maxThreadgroupMemoryBytes,
            threadgroupMemoryLimitedFraction: tgFraction,
            simdgroupsPerThreadgroup: simdgroups
        )
    }
}
