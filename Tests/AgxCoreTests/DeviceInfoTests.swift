import AgxCore
import Metal
import XCTest

final class DeviceInfoTests: XCTestCase {
    func testDetectDefaultMetalDeviceAndReflection() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("No Metal GPU available in this environment.")
        }

        let info = try GPUDeviceInfo.detectDefault()
        XCTAssertFalse(info.name.isEmpty)
        XCTAssertFalse(info.architectureName.isEmpty)
        XCTAssertGreaterThan(info.maxThreadgroupMemoryLength, 0)
        XCTAssertGreaterThan(info.maxThreadsPerThreadgroupWidth, 0)

        let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void saxpy(
            device const float* x [[buffer(0)]],
            device float* y [[buffer(1)]],
            constant float& a [[buffer(2)]],
            uint tid [[thread_position_in_grid]]
        ) {
            threadgroup float scratch[128];
            scratch[tid & 127] = x[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            y[tid] = fma(a, scratch[tid & 127], y[tid]);
        }
        """

        let refl = try MetalRunner.inspectPipeline(source: source, functionName: "saxpy")
        XCTAssertEqual(refl.functionName, "saxpy")
        XCTAssertEqual(refl.threadExecutionWidth, 32)
        XCTAssertGreaterThanOrEqual(refl.maxTotalThreadsPerThreadgroup, 256)
        XCTAssertEqual(refl.staticThreadgroupMemoryLength, 128 * MemoryLayout<Float>.size)
        XCTAssertEqual(refl.bufferBindings.count, 3)
        XCTAssertEqual(refl.bufferBindings.map(\.name), ["x", "y", "a"])
    }
}
