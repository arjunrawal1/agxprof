import AgxCore
import Foundation
import Metal
import XCTest

final class ExampleKernelsTests: XCTestCase {
    private var examplesDir: URL {
        // Resolve repository root relative to this test file: Tests/AgxCoreTests/ExampleKernelsTests.swift
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("examples", isDirectory: true)
    }

    func testStructBufferSpecPacking() throws {
        let spec = try BufferBindingSpec.parse("3:struct=u32:4096,f32:1e-5")
        XCTAssertEqual(spec.index, 3)
        XCTAssertTrue(spec.spec.isConstantScalar)
        XCTAssertEqual(spec.spec.byteLength, 8)
    }

    func testInspectAllExampleKernelsAIR() throws {
        let expected: [(file: String, fn: String, expectSpills: Bool, expectMMA: Bool)] = [
            ("vector_add.metal", "vector_add_f32", false, false),
            ("rmsnorm.metal", "rmsnorm_f32", false, false),
            ("gemm_naive.metal", "gemm_naive_f32", false, false),
            ("gemm_tiled.metal", "gemm_tiled_f32", false, false),
            ("gemm_simdgroup.metal", "gemm_simdgroup_f16", false, true),
            ("flash_attn_mini.metal", "flash_attn_fwd_f32", false, false),
            ("register_spill.metal", "register_spill_f32", true, false),
        ]

        for item in expected {
            let path = examplesDir.appendingPathComponent(item.file).path
            XCTAssertTrue(FileManager.default.fileExists(atPath: path), "Missing example \(item.file)")

            let ir: String
            do {
                ir = try AIRAnalyzer.emitTextualIR(inputPath: path)
            } catch AgxError.toolchainError {
                throw XCTSkip("Metal compiler toolchain unavailable in this environment.")
            }

            let parsed = AIRAnalyzer.parse(textualIR: ir, functionFilter: item.fn)
            XCTAssertEqual(parsed.count, 1, "Expected 1 kernel \(item.fn) in \(item.file)")
            let k = parsed[0]
            XCTAssertEqual(k.memory.hasSpillRisk, item.expectSpills, "Spill expectation mismatch for \(item.fn)")
            if item.expectMMA {
                XCTAssertGreaterThan(k.instructions.simdgroupMMA, 0, "Expected simdgroup MMA ops in \(item.fn)")
            }
        }
    }

    func testProfileExampleKernelsAndVerifySVGAndJSONRoundTrip() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal GPU available in this environment.")
        }
        // Skip heavy GPU progression assertions on paravirtualized CI runners while still validating execution
        let isParavirtual = dev.name.lowercased().contains("paravirtual")

        let ceilings = RooflineCeilings(
            deviceName: dev.name,
            architectureName: dev.architecture.name,
            gpuCoreCount: GPUDeviceInfo.detect(from: dev).gpuCoreCount,
            dramReadGBs: 360.0,
            dramWriteGBs: 340.0,
            dramCopyGBs: 360.0,
            dramTriadGBs: 350.0,
            slcWorkingSetBytes: 8 * 1024 * 1024,
            slcBandwidthGBs: 850.0,
            fp32TFLOPs: 10.3,
            fp16TFLOPs: 10.3,
            mmaFP16TFLOPs: 10.2
        )

        // 1. vector_add should be memory-bound (DRAM or SLC)
        let vecCount = 2_097_152
        let vecReq = ProfileRequest(
            inputPath: examplesDir.appendingPathComponent("vector_add.metal").path,
            functionName: "vector_add_f32",
            dispatchMode: .threads,
            dimensions: Dimensions3D(width: vecCount),
            threadgroupSize: Dimensions3D(width: 256),
            bufferSpecs: [
                BufferBindingSpec(index: 0, spec: .array(dtype: "f32x4", elementCount: vecCount)),
                BufferBindingSpec(index: 1, spec: .array(dtype: "f32x4", elementCount: vecCount)),
                BufferBindingSpec(index: 2, spec: .array(dtype: "f32x4", elementCount: vecCount)),
            ],
            initMode: .ones,
            warmupRuns: 2,
            timedRuns: 10,
            explicitBytes: Double(vecCount * 16 * 3),
            explicitFLOPs: Double(vecCount * 4),
            precisionOverride: .fp32
        )
        let vecReport = try MetalRunner.profile(request: vecReq, ceilings: ceilings, device: dev)
        XCTAssertGreaterThan(vecReport.timing.medianMs, 0)
        if !isParavirtual {
            XCTAssertTrue(
                vecReport.roofline.bottleneck == .dramBound || vecReport.roofline.bottleneck == .slcBound,
                "Expected vector_add to be memory-bound, got \(vecReport.roofline.bottleneck.rawValue)"
            )
        }

        // 2. Compare gemm_naive vs gemm_simdgroup
        let naiveReq = ProfileRequest(
            inputPath: examplesDir.appendingPathComponent("gemm_naive.metal").path,
            functionName: "gemm_naive_f32",
            dispatchMode: .threads,
            dimensions: Dimensions3D(width: 512, height: 512),
            threadgroupSize: Dimensions3D(width: 16, height: 16),
            bufferSpecs: [
                BufferBindingSpec(index: 0, spec: .array(dtype: "f32", elementCount: 512 * 512)),
                BufferBindingSpec(index: 1, spec: .array(dtype: "f32", elementCount: 512 * 512)),
                BufferBindingSpec(index: 2, spec: .array(dtype: "f32", elementCount: 512 * 512)),
                BufferBindingSpec(index: 3, spec: .scalarU32([512, 512, 512])),
            ],
            initMode: .ones,
            warmupRuns: 2,
            timedRuns: 8,
            explicitBytes: Double(3 * 512 * 512 * 4),
            explicitFLOPs: Double(2 * 512 * 512 * 512),
            precisionOverride: .fp32
        )
        let naiveReport = try MetalRunner.profile(request: naiveReq, ceilings: ceilings, device: dev)

        let sgReq = ProfileRequest(
            inputPath: examplesDir.appendingPathComponent("gemm_simdgroup.metal").path,
            functionName: "gemm_simdgroup_f16",
            dispatchMode: .grid,
            dimensions: Dimensions3D(width: 16, height: 16), // 16 * 32 = 512
            threadgroupSize: Dimensions3D(width: 128),
            bufferSpecs: [
                BufferBindingSpec(index: 0, spec: .array(dtype: "f16", elementCount: 512 * 512)),
                BufferBindingSpec(index: 1, spec: .array(dtype: "f16", elementCount: 512 * 512)),
                BufferBindingSpec(index: 2, spec: .array(dtype: "f16", elementCount: 512 * 512)),
                BufferBindingSpec(index: 3, spec: .scalarU32([512, 512, 512])),
            ],
            initMode: .ones,
            warmupRuns: 2,
            timedRuns: 8,
            explicitBytes: Double(3 * 512 * 512 * 2),
            explicitFLOPs: Double(2 * 512 * 512 * 512),
            precisionOverride: .simdgroupMatrixFP16
        )
        let sgReport = try MetalRunner.profile(request: sgReq, ceilings: ceilings, device: dev)
        if !isParavirtual {
            XCTAssertGreaterThan(
                sgReport.roofline.achievedTFLOPs,
                naiveReport.roofline.achievedTFLOPs,
                "Expected gemm_simdgroup_f16 (\(sgReport.roofline.achievedTFLOPs) TFLOP/s) to outperform gemm_naive_f32 (\(naiveReport.roofline.achievedTFLOPs) TFLOP/s)"
            )
        }

        // 3. Verify JSON snapshot round-trip
        let jsonText = try ReportFormatter.encodeJSON(sgReport)
        let tmpJSON = FileManager.default.temporaryDirectory.appendingPathComponent("agx-roundtrip-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpJSON) }
        try jsonText.write(to: tmpJSON, atomically: true, encoding: .utf8)
        let reloaded = try ProfileDiffer.loadReport(fromPath: tmpJSON.path)
        XCTAssertEqual(reloaded.kernelName, "gemm_simdgroup_f16")
        XCTAssertEqual(reloaded.timing.medianMs, sgReport.timing.medianMs, accuracy: 1e-6)

        // 4. Verify single-kernel & multi-kernel SVG are well-formed XML
        let singleSVG = RooflinePlotter.renderSVG(report: sgReport)
        XCTAssertNoThrow(try XMLDocument(xmlString: singleSVG, options: []))

        let multiSVG = RooflinePlotter.renderMultiKernelSVG(
            ceilings: ceilings,
            precision: .fp32,
            points: [
                .init(label: "vector_add_f32", arithmeticIntensity: 0.083, achievedTFLOPs: 0.03, bottleneck: "DRAM-BOUND", colorHex: "#38bdf8"),
                .init(label: "gemm_naive_f32", arithmeticIntensity: 170.7, achievedTFLOPs: 0.68, bottleneck: "ALU-BOUND", colorHex: "#f87171"),
                .init(label: "gemm_simdgroup_f16", arithmeticIntensity: 682.7, achievedTFLOPs: 5.46, bottleneck: "MATRIX-BOUND", colorHex: "#34d399"),
            ],
            progressionIndices: [1, 2]
        )
        XCTAssertNoThrow(try XMLDocument(xmlString: multiSVG, options: []))
    }
}
