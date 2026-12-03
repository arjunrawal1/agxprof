#include <metal_stdlib>
using namespace metal;

struct GemmDims {
    uint M;
    uint N;
    uint K;
};

// Stage 1: Naive FP32 GEMM (C = A * B).
// Each thread independently walks the entire K dimension from device memory without tiling.
kernel void gemm_naive_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmDims& dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= dims.M || col >= dims.N) return;

    float acc = 0.0f;
    uint rowOffset = row * dims.K;
    for (uint k = 0; k < dims.K; ++k) {
        acc = fma(A[rowOffset + k], B[k * dims.N + col], acc);
    }
    C[row * dims.N + col] = acc;
}
