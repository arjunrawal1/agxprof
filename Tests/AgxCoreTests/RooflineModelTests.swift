import AgxCore
import XCTest

final class RooflineModelTests: XCTestCase {
    private let m1MaxCeilings = RooflineCeilings(
        deviceName: "Apple M1 Max",
        gpuCoreCount: 32,
        dramReadGBs: 360.0,
        dramWriteGBs: 340.0,
        dramCopyGBs: 330.0,
        slcBandwidthGBs: 900.0,
        threadgroupBandwidthGBs: 2800.0,
        fp32TFLOPs: 10.4,
        fp16TFLOPs: 20.8,
        mmaFP16TFLOPs: 20.8
    )

    func testRidgePointCalculation() {
        let ridgeFP32 = m1MaxCeilings.ridgePoint(for: .fp32)
        XCTAssertEqual(ridgeFP32, (10.4 * 1000.0) / 360.0, accuracy: 1e-6)

        let ridgeFP16 = m1MaxCeilings.ridgePoint(for: .fp16)
        XCTAssertEqual(ridgeFP16, (20.8 * 1000.0) / 360.0, accuracy: 1e-6)
    }

    func testMemoryBoundClassification() {
        // Vector SAXPY-like workload: 2 FLOPs / 12 bytes = 0.167 FLOP/B at ~300 GB/s
        let bytes = 300.0e6
        let flops = 50.0e6
        let duration = 0.001 // 1 ms -> 300 GB/s (83.3% DRAM)
        let assessment = RooflineModel.evaluate(
            flops: flops,
            bytes: bytes,
            durationSeconds: duration,
            ceilings: m1MaxCeilings,
            precision: .fp32
        )
        XCTAssertEqual(assessment.bottleneck, .memoryBound)
        XCTAssertEqual(assessment.achievedBandwidthGBs, 300.0, accuracy: 1e-6)
        XCTAssertGreaterThan(assessment.dramUtilizationPercent, 80.0)
    }

    func testComputeBoundClassification() {
        // High-AI GEMM: 100 FLOP/B achieving 8.5 TFLOP/s FP32
        let flops = 8.5e9
        let bytes = 85.0e6
        let duration = 0.001
        let assessment = RooflineModel.evaluate(
            flops: flops,
            bytes: bytes,
            durationSeconds: duration,
            ceilings: m1MaxCeilings,
            precision: .fp32
        )
        XCTAssertEqual(assessment.bottleneck, .computeBound)
        XCTAssertEqual(assessment.achievedTFLOPs, 8.5, accuracy: 1e-6)
    }

    func testOccupancyEstimateAndTimingSummary() {
        let occ = RooflineModel.estimateOccupancy(
            threadsPerThreadgroup: 256,
            maxTotalThreadsPerThreadgroup: 1024,
            threadExecutionWidth: 32,
            staticThreadgroupMemoryBytes: 16_384,
            maxThreadgroupMemoryBytes: 32_768
        )
        XCTAssertEqual(occ.simdgroupsPerThreadgroup, 8)
        XCTAssertEqual(occ.threadgroupMemoryLimitedFraction, 0.5, accuracy: 1e-6)

        let summary = TimingSummary.compute(
            gpuDurationsMs: [1.2, 1.0, 1.1, 1.4, 1.3],
            cpuOverheadsMs: [0.04, 0.03, 0.05]
        )
        XCTAssertEqual(summary.samples, 5)
        XCTAssertEqual(summary.minMs, 1.0, accuracy: 1e-9)
        XCTAssertEqual(summary.medianMs, 1.2, accuracy: 1e-9)
        XCTAssertEqual(summary.cpuScheduleOverheadMs, 0.04, accuracy: 1e-9)
    }
}
