import AgxCore
import XCTest

final class RooflineModelTests: XCTestCase {
    private let m1MaxCeilings = RooflineCeilings(
        deviceName: "Apple M1 Max",
        architectureName: "applegpu_g13s",
        gpuCoreCount: 32,
        dramReadGBs: 360.0,
        dramWriteGBs: 340.0,
        dramCopyGBs: 330.0,
        dramTriadGBs: 350.0,
        slcWorkingSetBytes: 8 * 1024 * 1024,
        slcBandwidthGBs: 900.0,
        threadgroupBandwidthGBs: 2800.0,
        fp32TFLOPs: 10.4,
        fp16TFLOPs: 20.8,
        bf16Supported: false,
        mmaFP16TFLOPs: 20.8,
        mmaFP32TFLOPs: 10.4
    )

    func testRidgePointCalculation() {
        let ridgeFP32 = m1MaxCeilings.ridgePoint(for: .fp32)
        XCTAssertEqual(ridgeFP32, (10.4 * 1000.0) / 360.0, accuracy: 1e-6)

        let ridgeFP16 = m1MaxCeilings.ridgePoint(for: .fp16)
        XCTAssertEqual(ridgeFP16, (20.8 * 1000.0) / 360.0, accuracy: 1e-6)
    }

    func testDRAMBoundAndSLCBoundClassification() {
        // Vector SAXPY-like workload: 2 FLOPs / 12 bytes = 0.167 FLOP/B at 300 GB/s
        let dramAssessment = RooflineModel.evaluate(
            flops: 50.0e6,
            bytes: 300.0e6,
            durationSeconds: 0.001,
            ceilings: m1MaxCeilings,
            precision: .fp32
        )
        XCTAssertEqual(dramAssessment.bottleneck, .dramBound)
        XCTAssertEqual(dramAssessment.achievedBandwidthGBs, 300.0, accuracy: 1e-6)
        XCTAssertGreaterThan(dramAssessment.dramUtilizationPercent, 80.0)

        // SLC-resident workload achieving 650 GB/s (> 360 GB/s DRAM ceiling)
        let slcAssessment = RooflineModel.evaluate(
            flops: 650.0e6,
            bytes: 650.0e6,
            durationSeconds: 0.001,
            ceilings: m1MaxCeilings,
            precision: .fp32
        )
        XCTAssertEqual(slcAssessment.bottleneck, .slcBound)
    }

    func testALUBoundAndMatrixBoundClassification() {
        let aluAssessment = RooflineModel.evaluate(
            flops: 8.5e9,
            bytes: 85.0e6,
            durationSeconds: 0.001,
            ceilings: m1MaxCeilings,
            precision: .fp32
        )
        XCTAssertEqual(aluAssessment.bottleneck, .aluBound)
        XCTAssertEqual(aluAssessment.achievedTFLOPs, 8.5, accuracy: 1e-6)

        let mmaAssessment = RooflineModel.evaluate(
            flops: 16.0e9,
            bytes: 100.0e6,
            durationSeconds: 0.001,
            ceilings: m1MaxCeilings,
            precision: .simdgroupMatrixFP16
        )
        XCTAssertEqual(mmaAssessment.bottleneck, .matrixBound)
    }

    func testLaunchOverheadOccupancyAndSyncClassification() {
        let launchAssessment = RooflineModel.evaluate(
            flops: 1e6,
            bytes: 1e6,
            durationSeconds: 0.000_010, // 10 µs
            ceilings: m1MaxCeilings,
            precision: .fp32,
            cpuScheduleOverheadMs: 0.03
        )
        XCTAssertEqual(launchAssessment.bottleneck, .launchOverheadBound)

        let lowOcc = RooflineModel.estimateOccupancy(
            threadsPerThreadgroup: 256,
            maxTotalThreadsPerThreadgroup: 256,
            threadExecutionWidth: 32,
            staticThreadgroupMemoryBytes: 24_576,
            maxThreadgroupMemoryBytes: 32_768
        )
        XCTAssertEqual(lowOcc.concurrentThreadgroupsPerCoreLimit, 1)
        XCTAssertEqual(lowOcc.theoreticalOccupancyPercent, 25.0, accuracy: 1e-6)

        let occAssessment = RooflineModel.evaluate(
            flops: 20e6,
            bytes: 40e6,
            durationSeconds: 0.002,
            ceilings: m1MaxCeilings,
            precision: .fp32,
            occupancy: lowOcc
        )
        XCTAssertEqual(occAssessment.bottleneck, .occupancyLimited)

        var syncInst = AIRInstructionCounts()
        syncInst.threadgroupBarriers = 4
        let syncAIR = AIRKernelAnalysis(
            name: "barrier_heavy",
            targetTriple: nil,
            instructions: syncInst,
            memory: AIRMemoryCounts(),
            totalIRInstructions: 40
        )
        let syncAssessment = RooflineModel.evaluate(
            flops: 20e6,
            bytes: 40e6,
            durationSeconds: 0.002,
            ceilings: m1MaxCeilings,
            precision: .fp32,
            air: syncAIR
        )
        XCTAssertEqual(syncAssessment.bottleneck, .syncBound)
    }

    func testTimingSummaryAndCalibrationCacheRoundTrip() throws {
        let summary = TimingSummary.compute(
            gpuDurationsMs: [1.2, 1.0, 1.1, 1.4, 1.3],
            cpuOverheadsMs: [0.04, 0.03, 0.05]
        )
        XCTAssertEqual(summary.samples, 5)
        XCTAssertEqual(summary.minMs, 1.0, accuracy: 1e-9)
        XCTAssertEqual(summary.medianMs, 1.2, accuracy: 1e-9)
        XCTAssertEqual(summary.maxMs, 1.4, accuracy: 1e-9)
        XCTAssertEqual(summary.cpuScheduleOverheadMs, 0.04, accuracy: 1e-9)

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("agxprof-cache-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let dev = GPUDeviceInfo(
            name: "Apple M1 Max",
            architectureName: "applegpu_g13s",
            metalPluginName: "AGXMetalG13X",
            gpuCoreCount: 32,
            hasUnifiedMemory: true,
            recommendedMaxWorkingSetSize: 55_000_000_000,
            maxBufferLength: 40_000_000_000,
            maxThreadgroupMemoryLength: 32_768,
            maxThreadsPerThreadgroupWidth: 1024,
            maxThreadsPerThreadgroupHeight: 1024,
            maxThreadsPerThreadgroupDepth: 1024,
            supportedFamilies: ["apple7", "metal3"],
            counterSets: ["timestamp"],
            supportsStageBoundaryCounters: true,
            supportsDispatchBoundaryCounters: false
        )
        _ = try CalibrationCache.save(m1MaxCeilings, for: dev, directory: tmpDir)
        let loaded = CalibrationCache.load(for: dev, directory: tmpDir)
        XCTAssertEqual(loaded?.deviceName, m1MaxCeilings.deviceName)
        XCTAssertEqual(loaded?.dramReadGBs, m1MaxCeilings.dramReadGBs)
        XCTAssertEqual(loaded?.fp16TFLOPs, m1MaxCeilings.fp16TFLOPs)
    }
}
