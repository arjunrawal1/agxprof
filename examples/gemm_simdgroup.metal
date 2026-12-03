#include <metal_stdlib>
using namespace metal;

struct GemmDims {
    uint M;
    uint N;
    uint K;
};

// Stage 3: Apple Silicon simdgroup_matrix FP16 GEMM.
// Each threadgroup (128 threads = 4 simdgroups) computes a 32x32 output tile of C = A * B.
// Each simdgroup owns a 16x16 sub-tile via 4 independent simdgroup_half8x8 accumulators.
// Requires M, N, K to be multiples of 32 and launch TG=(128,1,1), grid=(N/32, M/32, 1).
kernel void gemm_simdgroup_f16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant GemmDims& dims [[buffer(3)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgIdx [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    threadgroup half As[BM * BK];
    threadgroup half Bs[BK * BN];

    uint blockRow = tgPos.y * BM;
    uint blockCol = tgPos.x * BN;

    // 4 simdgroups arranged 2x2 across the 32x32 output tile (each owns 16x16)
    uint sgRow = (sgIdx >> 1u) * 16u;
    uint sgCol = (sgIdx & 1u) * 16u;

    simdgroup_half8x8 acc00 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
    simdgroup_half8x8 acc01 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
    simdgroup_half8x8 acc10 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
    simdgroup_half8x8 acc11 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));

    // 128 threads cooperatively load 32x32 = 1024 halfs (8 halfs = 2 half4 per thread)
    uint loadRow = lid >> 2u;       // 0..31
    uint loadCol = (lid & 3u) * 8u; // 0, 8, 16, 24

    for (uint kBase = 0; kBase < dims.K; kBase += BK) {
        device const half4* aSrc = reinterpret_cast<device const half4*>(A + (blockRow + loadRow) * dims.K + kBase + loadCol);
        device const half4* bSrc = reinterpret_cast<device const half4*>(B + (kBase + loadRow) * dims.N + blockCol + loadCol);
        threadgroup half4* aDst = reinterpret_cast<threadgroup half4*>(As + loadRow * BK + loadCol);
        threadgroup half4* bDst = reinterpret_cast<threadgroup half4*>(Bs + loadRow * BN + loadCol);

        aDst[0] = aSrc[0];
        aDst[1] = aSrc[1];
        bDst[0] = bSrc[0];
        bDst[1] = bSrc[1];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sgRow + 0u) * BK + kk, BK);
            simdgroup_load(a1, As + (sgRow + 8u) * BK + kk, BK);
            simdgroup_load(b0, Bs + kk * BN + (sgCol + 0u), BN);
            simdgroup_load(b1, Bs + kk * BN + (sgCol + 8u), BN);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint outStride = dims.N;
    simdgroup_store(acc00, C + (blockRow + sgRow + 0u) * outStride + (blockCol + sgCol + 0u), outStride);
    simdgroup_store(acc01, C + (blockRow + sgRow + 0u) * outStride + (blockCol + sgCol + 8u), outStride);
    simdgroup_store(acc10, C + (blockRow + sgRow + 8u) * outStride + (blockCol + sgCol + 0u), outStride);
    simdgroup_store(acc11, C + (blockRow + sgRow + 8u) * outStride + (blockCol + sgCol + 8u), outStride);
}
