#include <metal_stdlib>
using namespace metal;

struct GemmDims {
    uint M;
    uint N;
    uint K;
};

// Stage 2: Threadgroup-tiled + 4x4 register-blocked FP32 GEMM (zero stack spills).
// Each 16x16 threadgroup computes a 64x64 output tile of C = A * B using BK=16 tiles in threadgroup memory.
// Explicit float4 register accumulators prevent LLVM AIR stack allocas.
kernel void gemm_tiled_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& dims [[buffer(3)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 16;

    threadgroup float As[BM][BK + 1];
    threadgroup float Bs[BK][BN + 1];

    uint blockRow = tgPos.y * BM;
    uint blockCol = tgPos.x * BN;
    uint rowBase = lid.y * 4u;
    uint colBase = lid.x * 4u;

    float4 c0 = float4(0.0f);
    float4 c1 = float4(0.0f);
    float4 c2 = float4(0.0f);
    float4 c3 = float4(0.0f);

    uint numTiles = (dims.K + BK - 1u) / BK;
    for (uint t = 0; t < numTiles; ++t) {
        uint kBase = t * BK;

        uint gColA = kBase + lid.x;
        uint gRowB = kBase + lid.y;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint gRowA = blockRow + rowBase + i;
            As[rowBase + i][lid.x] = (gRowA < dims.M && gColA < dims.K) ? A[gRowA * dims.K + gColA] : 0.0f;

            uint gColB = blockCol + colBase + i;
            Bs[lid.y][colBase + i] = (gRowB < dims.K && gColB < dims.N) ? B[gRowB * dims.N + gColB] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0; k < BK; ++k) {
            float4 bVec = float4(
                Bs[k][colBase + 0u],
                Bs[k][colBase + 1u],
                Bs[k][colBase + 2u],
                Bs[k][colBase + 3u]
            );
            c0 = fma(float4(As[rowBase + 0u][k]), bVec, c0);
            c1 = fma(float4(As[rowBase + 1u][k]), bVec, c1);
            c2 = fma(float4(As[rowBase + 2u][k]), bVec, c2);
            c3 = fma(float4(As[rowBase + 3u][k]), bVec, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r0 = blockRow + rowBase;
    uint cBase = blockCol + colBase;
    if (r0 + 3u < dims.M && cBase + 3u < dims.N) {
        *reinterpret_cast<device float4*>(C + (r0 + 0u) * dims.N + cBase) = c0;
        *reinterpret_cast<device float4*>(C + (r0 + 1u) * dims.N + cBase) = c1;
        *reinterpret_cast<device float4*>(C + (r0 + 2u) * dims.N + cBase) = c2;
        *reinterpret_cast<device float4*>(C + (r0 + 3u) * dims.N + cBase) = c3;
    }
}
