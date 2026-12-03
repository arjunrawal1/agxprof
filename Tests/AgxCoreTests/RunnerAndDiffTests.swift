import AgxCore
import Metal
import XCTest

final class RunnerAndDiffTests: XCTestCase {
    func testBufferAndDimensionParsing() throws {
        let b0 = try BufferBindingSpec.parse("0:f32[1024,256]")
        XCTAssertEqual(b0.index, 0)
        XCTAssertEqual(b0.spec, .array(dtype: "f32", elementCount: 262_144))
        XCTAssertEqual(b0.spec.byteLength, 262_144 * 4)

        let b1 = try BufferBindingSpec.parse("1:bytes=16M")
        XCTAssertEqual(b1.spec.byteLength, 16 * 1024 * 1024)

        let b2 = try BufferBindingSpec.parse("2:u32=4096")
        XCTAssertEqual(b2.spec, .scalarU32([4096]))
        XCTAssertTrue(b2.spec.isConstantScalar)

        let b3 = try BufferBindingSpec.parse("3:f32=2.5")
        XCTAssertEqual(b3.spec, .scalarF32([2.5]))

        let tg = try ThreadgroupMemorySpec.parse("0:16K")
        XCTAssertEqual(tg.index, 0)
        XCTAssertEqual(tg.bytes, 16_384)

        let d2 = try Dimensions3D.parse("1024,512")
        XCTAssertEqual(d2.width, 1024)
        XCTAssertEqual(d2.height, 512)
        XCTAssertEqual(d2.depth, 1)
        XCTAssertEqual(d2.total, 524_288)
    }

    func testEndToEndProfileSweepPlotAndDiff() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("No Metal GPU available in this environment.")
        }

        let tmpDir = FileManager.default.temporaryDirectory
        let metalURL = tmpDir.appendingPathComponent("agxprof-e2e-\(UUID().uuidString).metal")
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void triad_f32(
            device const float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            device float* c [[buffer(2)]],
            constant float& alpha [[buffer(3)]],
            uint tid [[thread_position_in_grid]]
        ) {
            c[tid] = fma(alpha, b[tid], a[tid]);
        }
        """
        try source.write(to: metalURL, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: metalURL) }

        let ceilings = RooflineCeilings(
            deviceName: "Test Apple GPU",
            architectureName: "applegpu_test",
            gpuCoreCount: 32,
            dramReadGBs: 360.0,
            dramWriteGBs: 340.0,
            dramCopyGBs: 330.0,
            dramTriadGBs: 350.0,
            slcWorkingSetBytes: 8 * 1024 * 1024,
            slcBandwidthGBs: 900.0,
            fp32TFLOPs: 10.4,
            fp16TFLOPs: 20.8
        )

        let n = 1_048_576
        let req = ProfileRequest(
            inputPath: metalURL.path,
            functionName: "triad_f32",
            dispatchMode: .threads,
            dimensions: Dimensions3D(width: n),
            bufferSpecs: [
                BufferBindingSpec(index: 0, spec: .array(dtype: "f32", elementCount: n)),
                BufferBindingSpec(index: 1, spec: .array(dtype: "f32", elementCount: n)),
                BufferBindingSpec(index: 2, spec: .array(dtype: "f32", elementCount: n)),
                BufferBindingSpec(index: 3, spec: .scalarF32([2.0])),
            ],
            initMode: .ones,
            warmupRuns: 3,
            timedRuns: 15,
            sweepThreadgroup: true,
            explicitBytes: Double(n * 4 * 3),
            explicitFLOPs: Double(n * 2)
        )

        let report = try MetalRunner.profile(request: req, ceilings: ceilings)
        XCTAssertEqual(report.kernelName, "triad_f32")
        XCTAssertGreaterThan(report.timing.medianMs, 0)
        XCTAssertGreaterThan(report.roofline.achievedBandwidthGBs, 10.0)
        XCTAssertNotNil(report.sweep)
        XCTAssertGreaterThanOrEqual(report.sweep?.count ?? 0, 4)

        let ascii = RooflinePlotter.renderASCII(ceilings: ceilings, assessment: report.roofline, kernelName: report.kernelName)
        XCTAssertTrue(ascii.contains("★"))

        let svg = RooflinePlotter.renderSVG(report: report)
        XCTAssertTrue(svg.contains("<svg"))
        XCTAssertTrue(svg.contains("triad_f32"))

        // Simulate a 20% regression and verify diff catches it
        let slowerTiming = TimingSummary(
            samples: report.timing.samples,
            minMs: report.timing.minMs * 1.2,
            p5Ms: report.timing.p5Ms * 1.2,
            medianMs: report.timing.medianMs * 1.2,
            meanMs: report.timing.meanMs * 1.2,
            p95Ms: report.timing.p95Ms * 1.2,
            maxMs: report.timing.maxMs * 1.2,
            stdDevMs: report.timing.stdDevMs,
            cvPercent: report.timing.cvPercent,
            cpuScheduleOverheadMs: report.timing.cpuScheduleOverheadMs
        )
        let regressed = ProfileReport(
            device: report.device,
            ceilings: report.ceilings,
            inputPath: report.inputPath,
            kernelName: report.kernelName,
            dispatchMode: report.dispatchMode,
            dispatchDimensions: report.dispatchDimensions,
            threadgroupSize: report.threadgroupSize,
            totalThreads: report.totalThreads,
            timing: slowerTiming,
            roofline: report.roofline,
            occupancy: report.occupancy,
            reflection: report.reflection,
            air: report.air,
            sweep: report.sweep,
            hints: report.hints
        )

        let diff = ProfileDiffer.diff(baseline: report, candidate: regressed, thresholdPercent: 5.0)
        XCTAssertTrue(diff.isRegression)
        XCTAssertEqual(diff.metrics[0].deltaPercent, 20.0, accuracy: 0.1)

        let md = ProfileDiffer.formatMarkdown(diff)
        XCTAssertTrue(md.contains("**REGRESSION**"))
        XCTAssertTrue(md.contains("| GPU Median Time |"))
    }

    func testLiveCalibrationQuickSmoke() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("No Metal GPU available in this environment.")
        }

        let quickConfig = BenchmarkConfig(
            dramBytes: 64 * 1024 * 1024,
            slcBytes: 4 * 1024 * 1024,
            warmupRuns: 2,
            timedRuns: 5,
            measureSustained: false
        )
        let ceilings = try RooflineBenchmarker.calibrate(config: quickConfig)
        XCTAssertGreaterThan(ceilings.dramReadGBs, 50.0)
        XCTAssertGreaterThan(ceilings.dramCopyGBs, 50.0)
        XCTAssertGreaterThan(ceilings.slcBandwidthGBs ?? 0, ceilings.dramReadGBs)
        XCTAssertGreaterThan(ceilings.fp32TFLOPs, 1.0)
        XCTAssertGreaterThan(ceilings.fp16TFLOPs, ceilings.fp32TFLOPs * 0.9)
        if let mma16 = ceilings.mmaFP16TFLOPs {
            XCTAssertGreaterThan(mma16, 1.0)
            XCTAssertLessThan(mma16, ceilings.fp32TFLOPs * 4.5)
        }
    }
}
