import Foundation
import Metal

public struct BenchmarkConfig: Sendable {
    public let dramBytes: Int
    public let slcBytes: Int
    public let warmupRuns: Int
    public let timedRuns: Int
    public let measureSustained: Bool
    public let soakSeconds: Double

    public init(
        dramBytes: Int = 256 * 1024 * 1024,
        slcBytes: Int = 8 * 1024 * 1024,
        warmupRuns: Int = 5,
        timedRuns: Int = 20,
        measureSustained: Bool = false,
        soakSeconds: Double = 5.0
    ) {
        self.dramBytes = dramBytes
        self.slcBytes = slcBytes
        self.warmupRuns = warmupRuns
        self.timedRuns = timedRuns
        self.measureSustained = measureSustained
        self.soakSeconds = soakSeconds
    }
}

public enum RooflineBenchmarker {
    private static let microbenchmarkMSL = """
    #include <metal_stdlib>
    using namespace metal;

    // 1. DRAM Read (1 thread per 4 float4 = 64B coalesced burst; simd_sum + sentinel prevents DCE)
    kernel void bench_read_f4(
        device const float4* src [[buffer(0)]],
        device float4* sink [[buffer(1)]],
        constant uint& count [[buffer(2)]],
        uint tid [[thread_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint base = tid * 4u;
        if (base + 3u < count) {
            float4 s = (src[base] + src[base + 1u]) + (src[base + 2u] + src[base + 3u]);
            float4 sgSum = simd_sum(s);
            uint sgId = tid >> 5u;
            if (lane == 0u && (sgId < 1024u || sgSum.x == -123456.0f)) {
                sink[sgId & 1023u] = sgSum;
            }
        }
    }

    // 2. DRAM Write (direct 1-thread-per-float4 coalesced store)
    kernel void bench_write_f4(
        device float4* dst [[buffer(0)]],
        constant float4& val [[buffer(1)]],
        constant uint& count [[buffer(2)]],
        uint tid [[thread_position_in_grid]]
    ) {
        if (tid < count) {
            dst[tid] = val + float4(float(tid & 7u) * 0.01f);
        }
    }

    // 3. DRAM Copy (direct 1-thread-per-float4 read + write)
    kernel void bench_copy_f4(
        device const float4* src [[buffer(0)]],
        device float4* dst [[buffer(1)]],
        constant uint& count [[buffer(2)]],
        uint tid [[thread_position_in_grid]]
    ) {
        if (tid < count) {
            dst[tid] = src[tid];
        }
    }

    // 4. STREAM Triad: dst[i] = a[i] + scalar * b[i]
    kernel void bench_triad_f4(
        device const float4* a [[buffer(0)]],
        device const float4* b [[buffer(1)]],
        device float4* dst [[buffer(2)]],
        constant float& alpha [[buffer(3)]],
        constant uint& count [[buffer(4)]],
        uint tid [[thread_position_in_grid]]
    ) {
        if (tid < count) {
            dst[tid] = fma(float4(alpha), b[tid], a[tid]);
        }
    }

    // 5. SLC Read (4x contiguous float4 unroll across SLC-resident buffer; simd_sum prevents DCE)
    kernel void bench_slc_read_f4(
        device const float4* src [[buffer(0)]],
        device float4* sink [[buffer(1)]],
        constant uint& count [[buffer(2)]],
        constant uint& passes [[buffer(3)]],
        uint tid [[thread_position_in_grid]],
        uint stride [[threads_per_grid]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        float4 a2 = float4(0.0f);
        float4 a3 = float4(0.0f);
        uint limit = count & ~3u;
        for (uint p = 0; p < passes; ++p) {
            for (uint i = tid * 4u; i < limit; i += stride * 4u) {
                a0 += src[i];
                a1 += src[i + 1u];
                a2 += src[i + 2u];
                a3 += src[i + 3u];
            }
        }
        float4 sgSum = simd_sum((a0 + a1) + (a2 + a3));
        uint sgId = tid >> 5u;
        if (lane == 0u && (sgId < 1024u || sgSum.x == -123456.0f)) {
            sink[sgId & 1023u] = sgSum;
        }
    }

    // 6. Threadgroup Memory Bandwidth (32-bit float tile: stride-1 conflict-free vs stride-32 32-way bank conflict)
    // Uses 4096 floats (16 KB): each of 4 simdgroups owns a 1024-float slice so stride=32 hits 32 DISTINCT
    // addresses in the same 32-bit bank (preventing hardware broadcast), while stride=1 hits 32 distinct banks.
    kernel void bench_tg_bw(
        device float* sink [[buffer(0)]],
        constant uint& iters [[buffer(1)]],
        constant uint& bankStride [[buffer(2)]],
        uint tid [[thread_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sgIdx [[simdgroup_index_in_threadgroup]]
    ) {
        threadgroup float tile[4096];
        for (uint k = lid; k < 4096u; k += 128u) {
            tile[k] = 1.0f + float(k & 63u) * 0.001f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc = 0.0f;
        uint base = sgIdx * 1024u + lane * bankStride;
        for (uint i = 0; i < iters; ++i) {
            uint step = i * 4u;
            uint i0 = (base + step) & 4095u;
            uint i1 = (base + step + 1u) & 4095u;
            uint i2 = (base + step + 2u) & 4095u;
            uint i3 = (base + step + 3u) & 4095u;
            acc += (tile[i0] + tile[i1]) + (tile[i2] + tile[i3]);
        }
        float sgSum = simd_sum(acc);
        uint sgId = tid >> 5u;
        if (lane == 0u && (sgId < 1024u || sgSum == -123456.0f)) {
            sink[sgId & 1023u] = sgSum;
        }
    }

    // 7. FP32 FMA Peak (8 independent float4 accumulators, 8x unrolled = 512 FLOPs/iter/thread)
    kernel void bench_fma_fp32(
        device float4* out [[buffer(0)]],
        constant float4& scale [[buffer(1)]],
        constant float4& bias [[buffer(2)]],
        constant uint& iters [[buffer(3)]],
        uint tid [[thread_position_in_grid]]
    ) {
        float4 a0 = float4(1.0f) + float4(float(tid & 15) * 0.001f);
        float4 a1 = a0 + float4(0.1f);
        float4 a2 = a0 + float4(0.2f);
        float4 a3 = a0 + float4(0.3f);
        float4 a4 = a0 + float4(0.4f);
        float4 a5 = a0 + float4(0.5f);
        float4 a6 = a0 + float4(0.6f);
        float4 a7 = a0 + float4(0.7f);
        float4 s = scale;
        float4 b = bias;

        for (uint i = 0; i < iters; ++i) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                a0 = fma(a0, s, b);
                a1 = fma(a1, s, b);
                a2 = fma(a2, s, b);
                a3 = fma(a3, s, b);
                a4 = fma(a4, s, b);
                a5 = fma(a5, s, b);
                a6 = fma(a6, s, b);
                a7 = fma(a7, s, b);
            }
        }
        out[tid] = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
    }

    // 8. FP16 FMA Peak (8 independent half4 accumulators, 8x unrolled = 512 FLOPs/iter/thread)
    kernel void bench_fma_fp16(
        device half4* out [[buffer(0)]],
        constant half4& scale [[buffer(1)]],
        constant half4& bias [[buffer(2)]],
        constant uint& iters [[buffer(3)]],
        uint tid [[thread_position_in_grid]]
    ) {
        half4 a0 = half4(1.0h) + half4(half(tid & 7) * 0.01h);
        half4 a1 = a0 + half4(0.05h);
        half4 a2 = a0 + half4(0.10h);
        half4 a3 = a0 + half4(0.15h);
        half4 a4 = a0 + half4(0.20h);
        half4 a5 = a0 + half4(0.25h);
        half4 a6 = a0 + half4(0.30h);
        half4 a7 = a0 + half4(0.35h);
        half4 s = scale;
        half4 b = bias;

        for (uint i = 0; i < iters; ++i) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                a0 = fma(a0, s, b);
                a1 = fma(a1, s, b);
                a2 = fma(a2, s, b);
                a3 = fma(a3, s, b);
                a4 = fma(a4, s, b);
                a5 = fma(a5, s, b);
                a6 = fma(a6, s, b);
                a7 = fma(a7, s, b);
            }
        }
        out[tid] = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
    }

    // 9. simdgroup_matrix FP16 Peak (4 independent 8x8 accumulators, 8x unrolled = 32768 FLOPs/iter/simdgroup)
    kernel void bench_mma_fp16(
        device const half* inA [[buffer(0)]],
        device const half* inB [[buffer(1)]],
        device half* outC [[buffer(2)]],
        constant uint& iters [[buffer(3)]],
        uint sgitg [[simdgroup_index_in_threadgroup]],
        uint tgPos [[threadgroup_position_in_grid]],
        uint sgsPerTG [[simdgroups_per_threadgroup]]
    ) {
        simdgroup_half8x8 ma;
        simdgroup_half8x8 mb;
        simdgroup_load(ma, inA, 8);
        simdgroup_load(mb, inB, 8);

        simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.1));
        simdgroup_half8x8 c1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.2));
        simdgroup_half8x8 c2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.3));
        simdgroup_half8x8 c3 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.4));

        for (uint i = 0; i < iters; ++i) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                simdgroup_multiply_accumulate(c0, ma, mb, c0);
                simdgroup_multiply_accumulate(c1, ma, mb, c1);
                simdgroup_multiply_accumulate(c2, ma, mb, c2);
                simdgroup_multiply_accumulate(c3, ma, mb, c3);
            }
        }

        // Fold all 4 accumulators into c0 so none can be dead-code-eliminated
        simdgroup_multiply_accumulate(c0, c1, c2, c0);
        simdgroup_multiply_accumulate(c0, c3, ma, c0);

        uint sgGlobal = tgPos * sgsPerTG + sgitg;
        if (sgGlobal < 64) {
            simdgroup_store(c0, outC + sgGlobal * 64, 8);
        }
    }

    // 10. simdgroup_matrix FP32 Peak (4 independent 8x8 accumulators, 8x unrolled = 32768 FLOPs/iter/simdgroup)
    kernel void bench_mma_fp32(
        device const float* inA [[buffer(0)]],
        device const float* inB [[buffer(1)]],
        device float* outC [[buffer(2)]],
        constant uint& iters [[buffer(3)]],
        uint sgitg [[simdgroup_index_in_threadgroup]],
        uint tgPos [[threadgroup_position_in_grid]],
        uint sgsPerTG [[simdgroups_per_threadgroup]]
    ) {
        simdgroup_float8x8 ma;
        simdgroup_float8x8 mb;
        simdgroup_load(ma, inA, 8);
        simdgroup_load(mb, inB, 8);

        simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.1f);
        simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.2f);
        simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.3f);
        simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.4f);

        for (uint i = 0; i < iters; ++i) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                simdgroup_multiply_accumulate(c0, ma, mb, c0);
                simdgroup_multiply_accumulate(c1, ma, mb, c1);
                simdgroup_multiply_accumulate(c2, ma, mb, c2);
                simdgroup_multiply_accumulate(c3, ma, mb, c3);
            }
        }

        // Fold all 4 accumulators into c0 so none can be dead-code-eliminated
        simdgroup_multiply_accumulate(c0, c1, c2, c0);
        simdgroup_multiply_accumulate(c0, c3, ma, c0);

        uint sgGlobal = tgPos * sgsPerTG + sgitg;
        if (sgGlobal < 64) {
            simdgroup_store(c0, outC + sgGlobal * 64, 8);
        }
    }
    """

    private static let bf16MicrobenchmarkMSL = """
    #include <metal_stdlib>
    using namespace metal;

    // 8 independent bfloat4 accumulators, manually unrolled 8x = 512 FLOPs/iter/thread.
    // Uses `a * s + b` because metal_math does not provide an `fma(bfloat4, bfloat4, bfloat4)` overload.
    kernel void bench_fma_bf16(
        device bfloat4* out [[buffer(0)]],
        constant bfloat4& scale [[buffer(1)]],
        constant bfloat4& bias [[buffer(2)]],
        constant uint& iters [[buffer(3)]],
        uint tid [[thread_position_in_grid]]
    ) {
        bfloat4 a0 = bfloat4(bfloat(1.0f)) + bfloat4(bfloat(float(tid & 7u) * 0.01f));
        bfloat4 a1 = a0 + bfloat4(bfloat(0.05f));
        bfloat4 a2 = a0 + bfloat4(bfloat(0.10f));
        bfloat4 a3 = a0 + bfloat4(bfloat(0.15f));
        bfloat4 a4 = a0 + bfloat4(bfloat(0.20f));
        bfloat4 a5 = a0 + bfloat4(bfloat(0.25f));
        bfloat4 a6 = a0 + bfloat4(bfloat(0.30f));
        bfloat4 a7 = a0 + bfloat4(bfloat(0.35f));
        bfloat4 s = scale;
        bfloat4 b = bias;

        for (uint i = 0; i < iters; ++i) {
            a0 = a0 * s + b; a1 = a1 * s + b; a2 = a2 * s + b; a3 = a3 * s + b;
            a4 = a4 * s + b; a5 = a5 * s + b; a6 = a6 * s + b; a7 = a7 * s + b;

            a0 = a0 * s + b; a1 = a1 * s + b; a2 = a2 * s + b; a3 = a3 * s + b;
            a4 = a4 * s + b; a5 = a5 * s + b; a6 = a6 * s + b; a7 = a7 * s + b;

            a0 = a0 * s + b; a1 = a1 * s + b; a2 = a2 * s + b; a3 = a3 * s + b;
            a4 = a4 * s + b; a5 = a5 * s + b; a6 = a6 * s + b; a7 = a7 * s + b;

            a0 = a0 * s + b; a1 = a1 * s + b; a2 = a2 * s + b; a3 = a3 * s + b;
            a4 = a4 * s + b; a5 = a5 * s + b; a6 = a6 * s + b; a7 = a7 * s + b;

            a0 = a0 * s + b; a1 = a1 * s + b; a2 = a2 * s + b; a3 = a3 * s + b;
            a4 = a4 * s + b; a5 = a5 * s + b; a6 = a6 * s + b; a7 = a7 * s + b;

            a0 = a0 * s + b; a1 = a1 * s + b; a2 = a2 * s + b; a3 = a3 * s + b;
            a4 = a4 * s + b; a5 = a5 * s + b; a6 = a6 * s + b; a7 = a7 * s + b;

            a0 = a0 * s + b; a1 = a1 * s + b; a2 = a2 * s + b; a3 = a3 * s + b;
            a4 = a4 * s + b; a5 = a5 * s + b; a6 = a6 * s + b; a7 = a7 * s + b;

            a0 = a0 * s + b; a1 = a1 * s + b; a2 = a2 * s + b; a3 = a3 * s + b;
            a4 = a4 * s + b; a5 = a5 * s + b; a6 = a6 * s + b; a7 = a7 * s + b;
        }
        out[tid] = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
    }
    """

    public static func calibrate(
        device: MTLDevice? = nil,
        config: BenchmarkConfig = BenchmarkConfig(),
        progress: ((String) -> Void)? = nil
    ) throws -> RooflineCeilings {
        guard let dev = device ?? MTLCreateSystemDefaultDevice() else {
            throw AgxError.noMetalDevice
        }
        guard let queue = dev.makeCommandQueue() else {
            throw AgxError.commandQueueUnavailable
        }

        let info = GPUDeviceInfo.detect(from: dev)
        let library: MTLLibrary
        do {
            library = try dev.makeLibrary(source: microbenchmarkMSL, options: nil)
        } catch {
            throw AgxError.compilationFailed(error.localizedDescription)
        }

        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw AgxError.functionNotFound(name)
            }
            return try dev.makeComputePipelineState(function: fn)
        }

        let readPSO = try makePSO("bench_read_f4")
        let writePSO = try makePSO("bench_write_f4")
        let copyPSO = try makePSO("bench_copy_f4")
        let triadPSO = try makePSO("bench_triad_f4")
        let slcPSO = try makePSO("bench_slc_read_f4")
        let tgPSO = try makePSO("bench_tg_bw")
        let fp32PSO = try makePSO("bench_fma_fp32")
        let fp16PSO = try makePSO("bench_fma_fp16")
        let mmaFP16PSO = try makePSO("bench_mma_fp16")
        let mmaFP32PSO = try makePSO("bench_mma_fp32")

        let timer = MetalTimestampTimer(device: dev)

        // Clamp DRAM working set cleanly against device working set size
        let maxSafe = Int(min(UInt64(config.dramBytes), dev.recommendedMaxWorkingSetSize / 12))
        let alignedDRAMBytes = max(16 * 1024 * 1024, (maxSafe / 16) * 16)
        let float4Count = alignedDRAMBytes / 16

        guard let bufA = dev.makeBuffer(length: alignedDRAMBytes, options: .storageModeShared),
              let bufB = dev.makeBuffer(length: alignedDRAMBytes, options: .storageModeShared),
              let bufC = dev.makeBuffer(length: alignedDRAMBytes, options: .storageModeShared),
              let sinkBuf = dev.makeBuffer(length: 1024 * 16, options: .storageModeShared)
        else {
            throw AgxError.invalidConfiguration("Failed to allocate DRAM calibration buffers.")
        }

        // Initialize buffers so pages are resident and checksums are non-zero
        initializeFloatBuffer(bufA, value: 1.25)
        initializeFloatBuffer(bufB, value: 0.75)

        let cores = info.gpuCoreCount ?? 16
        let readThreads = max(1, float4Count / 4)
        let memThreads = float4Count
        let memTG = 256

        // 1. DRAM Read
        progress?("Measuring DRAM read (\(alignedDRAMBytes / (1024 * 1024)) MB)...")
        var countU32 = UInt32(float4Count)
        let readSec = try timeKernel(
            queue: queue,
            timer: timer,
            warmup: config.warmupRuns,
            iters: config.timedRuns
        ) { enc in
            enc.setComputePipelineState(readPSO)
            enc.setBuffer(bufA, offset: 0, index: 0)
            enc.setBuffer(sinkBuf, offset: 0, index: 1)
            enc.setBytes(&countU32, length: 4, index: 2)
            enc.dispatchThreads(MTLSize(width: readThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: memTG, height: 1, depth: 1))
        }
        verifyNonZeroFloatChecksum(sinkBuf, count: 64)
        let dramReadGBs = (Double(alignedDRAMBytes) / readSec) / 1e9

        // 2. DRAM Write
        progress?("Measuring DRAM write (\(alignedDRAMBytes / (1024 * 1024)) MB)...")
        var writeVal = SIMD4<Float>(1.5, 2.5, 3.5, 4.5)
        let writeSec = try timeKernel(
            queue: queue,
            timer: timer,
            warmup: config.warmupRuns,
            iters: config.timedRuns
        ) { enc in
            enc.setComputePipelineState(writePSO)
            enc.setBuffer(bufC, offset: 0, index: 0)
            enc.setBytes(&writeVal, length: 16, index: 1)
            enc.setBytes(&countU32, length: 4, index: 2)
            enc.dispatchThreads(MTLSize(width: memThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: memTG, height: 1, depth: 1))
        }
        verifyNonZeroFloatChecksum(bufC, count: 64)
        let dramWriteGBs = (Double(alignedDRAMBytes) / writeSec) / 1e9

        // 3. DRAM Copy (2 * half-size = same total traffic, stays well above SLC)
        progress?("Measuring DRAM copy...")
        let copyBytes = alignedDRAMBytes
        let copySec = try timeKernel(
            queue: queue,
            timer: timer,
            warmup: config.warmupRuns,
            iters: config.timedRuns
        ) { enc in
            enc.setComputePipelineState(copyPSO)
            enc.setBuffer(bufA, offset: 0, index: 0)
            enc.setBuffer(bufC, offset: 0, index: 1)
            enc.setBytes(&countU32, length: 4, index: 2)
            enc.dispatchThreads(MTLSize(width: memThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: memTG, height: 1, depth: 1))
        }
        let dramCopyGBs = (Double(copyBytes * 2) / copySec) / 1e9

        // 4. DRAM Triad (2 reads + 1 write = 3 * alignedDRAMBytes)
        progress?("Measuring DRAM triad...")
        var alpha: Float = 1.5
        let triadSec = try timeKernel(
            queue: queue,
            timer: timer,
            warmup: config.warmupRuns,
            iters: config.timedRuns
        ) { enc in
            enc.setComputePipelineState(triadPSO)
            enc.setBuffer(bufA, offset: 0, index: 0)
            enc.setBuffer(bufB, offset: 0, index: 1)
            enc.setBuffer(bufC, offset: 0, index: 2)
            enc.setBytes(&alpha, length: 4, index: 3)
            enc.setBytes(&countU32, length: 4, index: 4)
            enc.dispatchThreads(MTLSize(width: memThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: memTG, height: 1, depth: 1))
        }
        let dramTriadGBs = (Double(alignedDRAMBytes * 3) / triadSec) / 1e9

        // 5. SLC / L2 Bandwidth (8 MB working set x 32 passes = 256 MB cache-resident traffic)
        progress?("Measuring SLC/L2 bandwidth (\(config.slcBytes / (1024 * 1024)) MB)...")
        let slcBytes = max(2 * 1024 * 1024, (config.slcBytes / 16) * 16)
        var slcCount = UInt32(slcBytes / 16)
        var slcPasses: UInt32 = 32
        guard let slcBuf = dev.makeBuffer(length: slcBytes, options: .storageModeShared) else {
            throw AgxError.invalidConfiguration("Failed to allocate SLC buffer.")
        }
        initializeFloatBuffer(slcBuf, value: 0.5)
        let slcThreads = min(Int(slcCount), max(32_768, cores * 2048))
        let slcSec = try timeKernel(
            queue: queue,
            timer: timer,
            warmup: config.warmupRuns,
            iters: config.timedRuns
        ) { enc in
            enc.setComputePipelineState(slcPSO)
            enc.setBuffer(slcBuf, offset: 0, index: 0)
            enc.setBuffer(sinkBuf, offset: 0, index: 1)
            enc.setBytes(&slcCount, length: 4, index: 2)
            enc.setBytes(&slcPasses, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: slcThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: memTG, height: 1, depth: 1))
        }
        verifyNonZeroFloatChecksum(sinkBuf, count: 64)
        let slcGBs = (Double(slcBytes) * Double(slcPasses) / slcSec) / 1e9

        // 6. Threadgroup Memory Bandwidth (32-bit float tile: conflict-free stride-1 vs 32-way bank-conflict stride-32)
        progress?("Measuring threadgroup memory bandwidth...")
        let tgTotalThreads = cores * 4096
        var tgIters: UInt32 = 1024
        var stride1: UInt32 = 1
        var strideConflict: UInt32 = 32
        // Each iter performs 4 float (16 B) threadgroup reads per thread
        let tgTotalBytes = Double(tgTotalThreads) * Double(tgIters) * 16.0
        let tgCleanSec = try timeKernel(
            queue: queue,
            timer: timer,
            warmup: config.warmupRuns,
            iters: config.timedRuns
        ) { enc in
            enc.setComputePipelineState(tgPSO)
            enc.setBuffer(sinkBuf, offset: 0, index: 0)
            enc.setBytes(&tgIters, length: 4, index: 1)
            enc.setBytes(&stride1, length: 4, index: 2)
            enc.dispatchThreads(MTLSize(width: tgTotalThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        verifyNonZeroFloatChecksum(sinkBuf, count: 64)
        let tgConflictSec = try timeKernel(
            queue: queue,
            timer: timer,
            warmup: config.warmupRuns,
            iters: config.timedRuns
        ) { enc in
            enc.setComputePipelineState(tgPSO)
            enc.setBuffer(sinkBuf, offset: 0, index: 0)
            enc.setBytes(&tgIters, length: 4, index: 1)
            enc.setBytes(&strideConflict, length: 4, index: 2)
            enc.dispatchThreads(MTLSize(width: tgTotalThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        verifyNonZeroFloatChecksum(sinkBuf, count: 64)
        let tgCleanGBs = (tgTotalBytes / tgCleanSec) / 1e9
        let tgConflictGBs = (tgTotalBytes / tgConflictSec) / 1e9

        // 7. FP32 FMA Peak
        progress?("Measuring FP32 FMA compute ceiling...")
        let computeThreads = max(65_536, cores * 4096)
        var fp32Iters: UInt32 = 1024
        var fp32Scale = SIMD4<Float>(0.9999, 0.9998, 0.9997, 0.9996)
        var fp32Bias = SIMD4<Float>(0.0001, 0.0002, 0.0003, 0.0004)
        guard let fp32Out = dev.makeBuffer(length: computeThreads * 16, options: .storageModeShared) else {
            throw AgxError.invalidConfiguration("Failed to allocate FP32 output buffer.")
        }
        // 8 accumulators * 4 lanes * 2 FLOPs/FMA * 8 unroll = 512 FLOPs per iter per thread
        let fp32TotalFLOPs = Double(computeThreads) * Double(fp32Iters) * 512.0
        let fp32Sec = try timeKernel(
            queue: queue,
            timer: timer,
            warmup: config.warmupRuns,
            iters: config.timedRuns
        ) { enc in
            enc.setComputePipelineState(fp32PSO)
            enc.setBuffer(fp32Out, offset: 0, index: 0)
            enc.setBytes(&fp32Scale, length: 16, index: 1)
            enc.setBytes(&fp32Bias, length: 16, index: 2)
            enc.setBytes(&fp32Iters, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: computeThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        verifyNonZeroFloatChecksum(fp32Out, count: 64)
        let fp32TFLOPs = (fp32TotalFLOPs / fp32Sec) / 1e12

        // 8. FP16 FMA Peak
        progress?("Measuring FP16 FMA compute ceiling...")
        var fp16Iters: UInt32 = 2048
        var fp16Scale = SIMD4<Float16>(0.995, 0.994, 0.993, 0.992)
        var fp16Bias = SIMD4<Float16>(0.005, 0.006, 0.007, 0.008)
        guard let fp16Out = dev.makeBuffer(length: computeThreads * 8, options: .storageModeShared) else {
            throw AgxError.invalidConfiguration("Failed to allocate FP16 output buffer.")
        }
        let fp16TotalFLOPs = Double(computeThreads) * Double(fp16Iters) * 512.0
        let fp16Sec = try timeKernel(
            queue: queue,
            timer: timer,
            warmup: config.warmupRuns,
            iters: config.timedRuns
        ) { enc in
            enc.setComputePipelineState(fp16PSO)
            enc.setBuffer(fp16Out, offset: 0, index: 0)
            enc.setBytes(&fp16Scale, length: 8, index: 1)
            enc.setBytes(&fp16Bias, length: 8, index: 2)
            enc.setBytes(&fp16Iters, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: computeThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        verifyNonZeroHalfChecksum(fp16Out, count: 64)
        let fp16TFLOPs = (fp16TotalFLOPs / fp16Sec) / 1e12

        // 9. Native BF16 FMA Peak (apple9+ / M3+ only; M1/M2 lack native BF16 ALU)
        let nativeBF16 = dev.supportsFamily(.apple9)
        var bf16TFLOPs: Double?
        if nativeBF16 {
            progress?("Measuring native BF16 FMA compute ceiling...")
            do {
                let bfLib = try dev.makeLibrary(source: bf16MicrobenchmarkMSL, options: nil)
                guard let bfFn = bfLib.makeFunction(name: "bench_fma_bf16") else {
                    throw AgxError.functionNotFound("bench_fma_bf16")
                }
                let bfPSO = try dev.makeComputePipelineState(function: bfFn)
                guard let bfOut = dev.makeBuffer(length: computeThreads * 8, options: .storageModeShared) else {
                    throw AgxError.invalidConfiguration("Failed to allocate BF16 output buffer.")
                }
                var bfIters: UInt32 = 2048
                // BF16 encoding of 0.99609375 (0x3F7F) and 0.00390625 (0x3B80)
                var bfScale: (UInt16, UInt16, UInt16, UInt16) = (0x3F7F, 0x3F7F, 0x3F7F, 0x3F7F)
                var bfBias: (UInt16, UInt16, UInt16, UInt16) = (0x3B80, 0x3B80, 0x3B80, 0x3B80)
                let bfTotalFLOPs = Double(computeThreads) * Double(bfIters) * 512.0
                let bfSec = try timeKernel(
                    queue: queue,
                    timer: timer,
                    warmup: config.warmupRuns,
                    iters: config.timedRuns,
                    encode: { enc in
                        enc.setComputePipelineState(bfPSO)
                        enc.setBuffer(bfOut, offset: 0, index: 0)
                        enc.setBytes(&bfScale, length: 8, index: 1)
                        enc.setBytes(&bfBias, length: 8, index: 2)
                        enc.setBytes(&bfIters, length: 4, index: 3)
                        enc.dispatchThreads(MTLSize(width: computeThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                )
                bf16TFLOPs = (bfTotalFLOPs / bfSec) / 1e12
            } catch {
                progress?("Warning: BF16 benchmark failed on Apple9+ GPU: \(error.localizedDescription)")
            }
        }

        // 10. simdgroup_matrix FP16 & FP32 Peak
        progress?("Measuring simdgroup_matrix (FP16 & FP32) compute ceilings...")
        let mmaTGs = max(256, cores * 32)
        let mmaSGsPerTG = 8 // 256 threads per TG
        let totalSGs = mmaTGs * mmaSGsPerTG
        var mmaIters: UInt32 = 512
        // 4 accumulators * 8 unroll * 1024 FLOPs per 8x8x8 MMA = 32,768 FLOPs per iter per simdgroup
        let mmaTotalFLOPs = Double(totalSGs) * Double(mmaIters) * 32_768.0

        var mmaFP16TFLOPs: Double?
        if let mmaInA = dev.makeBuffer(length: 64 * 2, options: .storageModeShared),
           let mmaInB = dev.makeBuffer(length: 64 * 2, options: .storageModeShared),
           let mmaOut = dev.makeBuffer(length: 64 * 64 * 2, options: .storageModeShared) {
            initializeHalfBuffer(mmaInA, value: Float16(0.125))
            initializeHalfBuffer(mmaInB, value: Float16(0.125))
            let sec = try timeKernel(
                queue: queue,
                timer: timer,
                warmup: config.warmupRuns,
                iters: config.timedRuns
            ) { enc in
                enc.setComputePipelineState(mmaFP16PSO)
                enc.setBuffer(mmaInA, offset: 0, index: 0)
                enc.setBuffer(mmaInB, offset: 0, index: 1)
                enc.setBuffer(mmaOut, offset: 0, index: 2)
                enc.setBytes(&mmaIters, length: 4, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: mmaTGs, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: mmaSGsPerTG * 32, height: 1, depth: 1)
                )
            }
            verifyNonZeroHalfChecksum(mmaOut, count: 64)
            mmaFP16TFLOPs = (mmaTotalFLOPs / sec) / 1e12
        }

        var mmaFP32TFLOPs: Double?
        if let mmaInA = dev.makeBuffer(length: 64 * 4, options: .storageModeShared),
           let mmaInB = dev.makeBuffer(length: 64 * 4, options: .storageModeShared),
           let mmaOut = dev.makeBuffer(length: 64 * 64 * 4, options: .storageModeShared) {
            initializeFloatBuffer(mmaInA, value: 0.125)
            initializeFloatBuffer(mmaInB, value: 0.125)
            let sec = try timeKernel(
                queue: queue,
                timer: timer,
                warmup: config.warmupRuns,
                iters: config.timedRuns
            ) { enc in
                enc.setComputePipelineState(mmaFP32PSO)
                enc.setBuffer(mmaInA, offset: 0, index: 0)
                enc.setBuffer(mmaInB, offset: 0, index: 1)
                enc.setBuffer(mmaOut, offset: 0, index: 2)
                enc.setBytes(&mmaIters, length: 4, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: mmaTGs, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: mmaSGsPerTG * 32, height: 1, depth: 1)
                )
            }
            verifyNonZeroFloatChecksum(mmaOut, count: 64)
            mmaFP32TFLOPs = (mmaTotalFLOPs / sec) / 1e12
        }

        // 11. Optional sustained thermal soak
        var sustainedResult: SustainedCeilings?
        if config.measureSustained {
            progress?("Running thermal soak (\(String(format: "%.1f", config.soakSeconds))s) for sustained ceilings...")
            let soakEnd = Date().addingTimeInterval(config.soakSeconds)
            while Date() < soakEnd {
                guard let cmd = queue.makeCommandBuffer(),
                      let enc = cmd.makeComputeCommandEncoder()
                else { break }
                enc.setComputePipelineState(fp16PSO)
                enc.setBuffer(fp16Out, offset: 0, index: 0)
                enc.setBytes(&fp16Scale, length: 8, index: 1)
                enc.setBytes(&fp16Bias, length: 8, index: 2)
                enc.setBytes(&fp16Iters, length: 4, index: 3)
                enc.dispatchThreads(MTLSize(width: computeThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
            }

            let susCopySec = try timeKernel(queue: queue, timer: timer, warmup: 2, iters: 10) { enc in
                enc.setComputePipelineState(copyPSO)
                enc.setBuffer(bufA, offset: 0, index: 0)
                enc.setBuffer(bufC, offset: 0, index: 1)
                enc.setBytes(&countU32, length: 4, index: 2)
                enc.dispatchThreads(MTLSize(width: memThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: memTG, height: 1, depth: 1))
            }
            let susFP32Sec = try timeKernel(queue: queue, timer: timer, warmup: 2, iters: 10) { enc in
                enc.setComputePipelineState(fp32PSO)
                enc.setBuffer(fp32Out, offset: 0, index: 0)
                enc.setBytes(&fp32Scale, length: 16, index: 1)
                enc.setBytes(&fp32Bias, length: 16, index: 2)
                enc.setBytes(&fp32Iters, length: 4, index: 3)
                enc.dispatchThreads(MTLSize(width: computeThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            let susFP16Sec = try timeKernel(queue: queue, timer: timer, warmup: 2, iters: 10) { enc in
                enc.setComputePipelineState(fp16PSO)
                enc.setBuffer(fp16Out, offset: 0, index: 0)
                enc.setBytes(&fp16Scale, length: 8, index: 1)
                enc.setBytes(&fp16Bias, length: 8, index: 2)
                enc.setBytes(&fp16Iters, length: 4, index: 3)
                enc.dispatchThreads(MTLSize(width: computeThreads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            let susCopyGBs = (Double(copyBytes * 2) / susCopySec) / 1e9
            let susFP32 = (fp32TotalFLOPs / susFP32Sec) / 1e12
            let susFP16 = (fp16TotalFLOPs / susFP16Sec) / 1e12
            let dramThrottle = max(0, (1.0 - susCopyGBs / max(dramCopyGBs, 1e-9)) * 100.0)
            let compThrottle = max(0, (1.0 - susFP16 / max(fp16TFLOPs, 1e-9)) * 100.0)

            sustainedResult = SustainedCeilings(
                soakSeconds: config.soakSeconds,
                dramCopyGBs: susCopyGBs,
                fp32TFLOPs: susFP32,
                fp16TFLOPs: susFP16,
                dramThrottlePercent: dramThrottle,
                computeThrottlePercent: compThrottle
            )
        }

        return RooflineCeilings(
            deviceName: info.name,
            architectureName: info.architectureName,
            gpuCoreCount: info.gpuCoreCount,
            dramWorkingSetBytes: alignedDRAMBytes,
            dramReadGBs: dramReadGBs,
            dramWriteGBs: dramWriteGBs,
            dramCopyGBs: dramCopyGBs,
            dramTriadGBs: dramTriadGBs,
            slcWorkingSetBytes: slcBytes,
            slcBandwidthGBs: slcGBs,
            threadgroupBandwidthGBs: tgCleanGBs,
            threadgroupConflictBandwidthGBs: tgConflictGBs,
            fp32TFLOPs: fp32TFLOPs,
            fp16TFLOPs: fp16TFLOPs,
            bf16TFLOPs: bf16TFLOPs,
            bf16Supported: nativeBF16,
            mmaFP16TFLOPs: mmaFP16TFLOPs,
            mmaFP32TFLOPs: mmaFP32TFLOPs,
            sustained: sustainedResult
        )
    }

    private static func timeKernel(
        queue: MTLCommandQueue,
        timer: MetalTimestampTimer,
        warmup: Int,
        iters: Int,
        encode: (MTLComputeCommandEncoder) -> Void
    ) throws -> Double {
        for _ in 0..<warmup {
            guard let cmd = queue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder()
            else {
                throw AgxError.commandQueueUnavailable
            }
            encode(enc)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        }

        var durationsSec: [Double] = []
        durationsSec.reserveCapacity(iters)

        for _ in 0..<iters {
            let sample = try timer.measureSingleEncoder(queue: queue, encode: encode)
            if sample.gpuSeconds > 0 {
                durationsSec.append(sample.gpuSeconds)
            }
        }

        guard !durationsSec.isEmpty else {
            throw AgxError.invalidConfiguration("GPU benchmark produced zero valid timing samples.")
        }
        durationsSec.sort()
        // Use best-quartile / p20 or median? For hardware ceilings, median avoids both single-outlier noise and thermal dips.
        return durationsSec[durationsSec.count / 2]
    }

    private static func initializeFloatBuffer(_ buffer: MTLBuffer, value: Float) {
        let count = buffer.length / MemoryLayout<Float>.size
        let ptr = buffer.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count {
            ptr[i] = value + Float(i & 15) * 0.001
        }
    }

    private static func initializeHalfBuffer(_ buffer: MTLBuffer, value: Float16) {
        let count = buffer.length / MemoryLayout<Float16>.size
        let ptr = buffer.contents().bindMemory(to: Float16.self, capacity: count)
        for i in 0..<count {
            ptr[i] = value
        }
    }

    private static func verifyNonZeroFloatChecksum(_ buffer: MTLBuffer, count: Int) {
        let n = min(count, buffer.length / MemoryLayout<Float>.size)
        let ptr = buffer.contents().bindMemory(to: Float.self, capacity: n)
        var sum: Double = 0
        for i in 0..<n {
            let v = ptr[i]
            if v.isFinite {
                sum += abs(Double(v))
            }
        }
        precondition(sum > 0, "Microbenchmark produced zero checksum — potential DCE or execution failure.")
    }

    private static func verifyNonZeroHalfChecksum(_ buffer: MTLBuffer, count: Int) {
        let n = min(count, buffer.length / MemoryLayout<Float16>.size)
        let ptr = buffer.contents().bindMemory(to: Float16.self, capacity: n)
        var sum: Double = 0
        for i in 0..<n {
            let v = ptr[i]
            if v.isFinite {
                sum += abs(Double(v))
            }
        }
        precondition(sum > 0, "FP16 microbenchmark produced zero checksum — potential DCE or execution failure.")
    }
}
