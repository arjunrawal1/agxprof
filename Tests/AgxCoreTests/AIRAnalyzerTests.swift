import AgxCore
import XCTest

final class AIRAnalyzerTests: XCTestCase {
    func testParseFMAAndMemorySpaces() {
        let sampleIR = """
        target triple = "air64_v28-apple-macosx26.0.0"

        define void @vec_fma(float addrspace(1)* %0, float addrspace(1)* %1, float addrspace(1)* %2, float addrspace(2)* %3) {
          %5 = load float, float addrspace(1)* %0, align 4
          store float %5, float addrspace(3)* null, align 4
          tail call void @air.wg.barrier(i32 2, i32 1)
          %6 = load float, float addrspace(3)* null, align 4
          %7 = load float, float addrspace(1)* %1, align 4
          %8 = load float, float addrspace(2)* %3, align 4
          %9 = tail call fast float @air.fma.f32(float %6, float %7, float %8)
          %10 = tail call fast float @air.fast_exp.f32(float %9)
          %11 = fadd fast float %10, 1.000000e+00
          store float %11, float addrspace(1)* %2, align 4
          ret void
        }
        """

        let kernels = AIRAnalyzer.parse(textualIR: sampleIR)
        XCTAssertEqual(kernels.count, 1)
        let k = kernels[0]
        XCTAssertEqual(k.name, "vec_fma")
        XCTAssertEqual(k.targetTriple, "air64_v28-apple-macosx26.0.0")
        XCTAssertEqual(k.instructions.fpFMA, 1)
        XCTAssertEqual(k.instructions.fpAddSubMul, 1)
        XCTAssertEqual(k.instructions.specialFunctions, 1)
        XCTAssertEqual(k.instructions.threadgroupBarriers, 1)
        XCTAssertEqual(k.memory.deviceLoads, 2)
        XCTAssertEqual(k.memory.deviceStores, 1)
        XCTAssertEqual(k.memory.constantLoads, 1)
        XCTAssertEqual(k.memory.threadgroupLoads, 1)
        XCTAssertEqual(k.memory.threadgroupStores, 1)
        XCTAssertEqual(k.memory.estimatedDeviceBytes, 12)
        XCTAssertFalse(k.memory.hasSpillRisk)
    }

    func testParseSimdgroupMatrixAndStackSpills() {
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
          %4 = load float, float addrspace(1)* %0, align 4
          store float %4, float* null, align 4
          %5 = load float, float* null, align 4
          store float %5, float addrspace(1)* %1, align 4
          ret void
        }
        """

        let kernels = AIRAnalyzer.parse(textualIR: sampleIR)
        XCTAssertEqual(kernels.count, 2)

        let matmul = kernels[0]
        XCTAssertEqual(matmul.name, "matmul_sg")
        XCTAssertEqual(matmul.instructions.simdgroupMMA, 1)
        XCTAssertEqual(matmul.memory.simdgroupMatrixLoads, 2)
        XCTAssertEqual(matmul.memory.simdgroupMatrixStores, 1)
        XCTAssertEqual(matmul.instructions.estimatedStaticFLOPs, 32.0, accuracy: 1e-6)

        let spill = kernels[1]
        XCTAssertEqual(spill.name, "spill_kernel")
        XCTAssertEqual(spill.memory.privateStackAllocas, 1)
        XCTAssertEqual(spill.memory.privateStackLoads, 1)
        XCTAssertEqual(spill.memory.privateStackStores, 1)
        XCTAssertTrue(spill.memory.hasSpillRisk)
    }

    func testCompareRegressionDiff() {
        let diff = ReportFormatter.compareMedianMs(
            kernelName: "flash_fwd_f16",
            baselineMs: 1.0,
            candidateMs: 1.12,
            regressionThresholdPercent: 5.0
        )
        XCTAssertTrue(diff.isRegression)
        XCTAssertEqual(diff.deltaPercent, 12.0, accuracy: 1e-6)
    }

    func testLiveMetalCompilationToAIR() throws {
        let tmpDir = FileManager.default.temporaryDirectory
        let metalURL = tmpDir.appendingPathComponent("agxprof-test-\(UUID().uuidString).metal")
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
        defer { try? FileManager.default.removeItem(at: metalURL) }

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
        XCTAssertGreaterThanOrEqual(k.instructions.fpFMA, 1)
        XCTAssertGreaterThanOrEqual(k.instructions.threadgroupBarriers, 1)
        XCTAssertGreaterThanOrEqual(k.memory.deviceLoads, 2)
        XCTAssertGreaterThanOrEqual(k.memory.deviceStores, 1)
        XCTAssertGreaterThanOrEqual(k.memory.threadgroupLoads, 1)
        XCTAssertGreaterThanOrEqual(k.memory.threadgroupStores, 1)
    }
}
