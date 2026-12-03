import AgxCore
import XCTest

final class AIRAnalyzerTests: XCTestCase {
    func testParseFMAAndMemorySpacesAndMetadata() {
        let sampleIR = """
        target triple = "air64_v28-apple-macosx26.0.0"
        @_ZZ7vec_fmaE4tile = internal unnamed_addr addrspace(3) global [256 x float] undef, align 4

        define void @vec_fma(float addrspace(1)* %0, float addrspace(1)* %1, float addrspace(1)* %2, float addrspace(2)* %3) {
          %5 = load float, float addrspace(1)* %0, align 4
          %6 = getelementptr inbounds [256 x float], [256 x float] addrspace(3)* @_ZZ7vec_fmaE4tile, i64 0, i64 0
          store float %5, float addrspace(3)* %6, align 4
          tail call void @air.wg.barrier(i32 2, i32 1)
          %7 = load float, float addrspace(3)* %6, align 4
          %8 = load float, float addrspace(1)* %1, align 4
          %9 = load float, float addrspace(2)* %3, align 4
          %10 = tail call fast float @air.fma.f32(float %7, float %8, float %9)
          %11 = tail call fast float @air.fast_exp.f32(float %10)
          %12 = fadd fast float %11, 1.000000e+00
          store float %12, float addrspace(1)* %2, align 4
          ret void
        }

        !air.kernel = !{!9}
        !9 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, float addrspace(2)*)* @vec_fma, !10, !11}
        !10 = !{}
        !11 = !{!12, !13}
        !12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
        !13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
        """

        let kernels = AIRAnalyzer.parse(textualIR: sampleIR)
        XCTAssertEqual(kernels.count, 1)
        let k = kernels[0]
        XCTAssertEqual(k.name, "vec_fma")
        XCTAssertEqual(k.targetTriple, "air64_v28-apple-macosx26.0.0")
        XCTAssertEqual(k.instructions.fp32FMA, 1)
        XCTAssertEqual(k.instructions.fp32ALU, 1)
        XCTAssertEqual(k.instructions.specialFunctions, 1)
        XCTAssertEqual(k.instructions.threadgroupBarriers, 1)
        XCTAssertEqual(k.memory.deviceLoads, 2)
        XCTAssertEqual(k.memory.deviceStores, 1)
        XCTAssertEqual(k.memory.constantLoads, 1)
        XCTAssertEqual(k.memory.threadgroupLoads, 1)
        XCTAssertEqual(k.memory.threadgroupStores, 1)
        XCTAssertEqual(k.memory.estimatedDeviceBytes, 12)
        XCTAssertEqual(k.staticThreadgroupGlobalBytes, 1024)
        XCTAssertEqual(k.metadataArguments.count, 2)
        XCTAssertEqual(k.metadataArguments[0].argName, "a")
        XCTAssertEqual(k.metadataArguments[1].access, "read-write")
        XCTAssertFalse(k.memory.hasSpillRisk)
    }

    func testParseSimdgroupMatrixLoopsAndStackSpills() {
        let sampleIR = """
        define void @matmul_sg(half addrspace(1)* %0, half addrspace(1)* %1, half addrspace(1)* %2) {
          %4 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(half addrspace(1)* %0)
          %5 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(half addrspace(1)* %1)
          %6 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f16.v64f16.v64f16(<64 x half> %4, <64 x half> %5, <64 x half> %4)
          tail call void @air.simdgroup_matrix_8x8_store.v64f16.p1f16(<64 x half> %6, half addrspace(1)* %2)
          ret void
        }

        define void @spill_kernel(float addrspace(1)* %0, float addrspace(1)* %1) {
          %3 = alloca [32 x float], align 4
          br label %10
        10:
          %4 = load float, float addrspace(1)* %0, align 4
          store float %4, float* null, align 4
          %5 = load float, float* null, align 4
          store float %5, float addrspace(1)* %1, align 4
          br i1 true, label %10, label %11, !llvm.loop !63
        11:
          ret void
        }
        """

        let kernels = AIRAnalyzer.parse(textualIR: sampleIR)
        XCTAssertEqual(kernels.count, 2)

        let matmul = kernels[0]
        XCTAssertEqual(matmul.name, "matmul_sg")
        XCTAssertEqual(matmul.instructions.simdgroupMMA, 1)
        XCTAssertEqual(matmul.instructions.dominantPrecision, .simdgroupMatrixFP16)
        XCTAssertEqual(matmul.memory.simdgroupMatrixLoads, 2)
        XCTAssertEqual(matmul.memory.simdgroupMatrixStores, 1)
        XCTAssertEqual(matmul.instructions.estimatedStaticFLOPs, 32.0, accuracy: 1e-6)

        let spill = kernels[1]
        XCTAssertEqual(spill.name, "spill_kernel")
        XCTAssertEqual(spill.memory.privateStackAllocas, 1)
        XCTAssertEqual(spill.memory.privateStackBytes, 128)
        XCTAssertEqual(spill.memory.privateStackLoads, 1)
        XCTAssertEqual(spill.memory.privateStackStores, 1)
        XCTAssertTrue(spill.memory.hasSpillRisk)
        XCTAssertTrue(spill.hasLoops)
        XCTAssertEqual(spill.instructions.branches, 1)
    }

    func testLiveMetalCompilationToAIRAndMetallib() throws {
        let tmpDir = FileManager.default.temporaryDirectory
        let base = "agxprof-test-\(UUID().uuidString)"
        let metalURL = tmpDir.appendingPathComponent("\(base).metal")
        let airURL = tmpDir.appendingPathComponent("\(base).air")
        let libURL = tmpDir.appendingPathComponent("\(base).metallib")

        let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void live_fma(
            device const float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            device float* c [[buffer(2)]],
            uint tid [[thread_position_in_grid]]
        ) {
            threadgroup float smem[64];
            smem[tid & 63] = a[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            c[tid] = fma(smem[tid & 63], b[tid], 1.0f);
        }
        """
        try source.write(to: metalURL, atomically: true, encoding: .utf8)
        defer {
            try? FileManager.default.removeItem(at: metalURL)
            try? FileManager.default.removeItem(at: airURL)
            try? FileManager.default.removeItem(at: libURL)
        }

        let ir: String
        do {
            ir = try AIRAnalyzer.emitTextualIR(inputPath: metalURL.path)
        } catch AgxError.toolchainError {
            throw XCTSkip("Metal compiler toolchain (xcrun metal) is unavailable in this environment.")
        }

        let parsed = AIRAnalyzer.parse(textualIR: ir, functionFilter: "live_fma")
        XCTAssertEqual(parsed.count, 1)
        let k = parsed[0]
        XCTAssertEqual(k.name, "live_fma")
        XCTAssertGreaterThanOrEqual(k.instructions.fp32FMA, 1)
        XCTAssertGreaterThanOrEqual(k.instructions.threadgroupBarriers, 1)
        XCTAssertGreaterThanOrEqual(k.memory.deviceLoads, 2)
        XCTAssertGreaterThanOrEqual(k.memory.deviceStores, 1)
        XCTAssertGreaterThanOrEqual(k.memory.threadgroupLoads, 1)
        XCTAssertGreaterThanOrEqual(k.memory.threadgroupStores, 1)

        // Also verify .metallib disassembly path via xcrun metal-objdump
        let p1 = Process()
        p1.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        p1.arguments = ["metal", "-O2", "-c", metalURL.path, "-o", airURL.path]
        try p1.run(); p1.waitUntilExit()
        XCTAssertEqual(p1.terminationStatus, 0)

        let p2 = Process()
        p2.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        p2.arguments = ["metallib", airURL.path, "-o", libURL.path]
        try p2.run(); p2.waitUntilExit()
        XCTAssertEqual(p2.terminationStatus, 0)

        let libIR = try AIRAnalyzer.emitTextualIR(inputPath: libURL.path)
        let libParsed = AIRAnalyzer.parse(textualIR: libIR, functionFilter: "live_fma")
        XCTAssertEqual(libParsed.count, 1)
        XCTAssertGreaterThanOrEqual(libParsed[0].instructions.fp32FMA, 1)
    }
}
