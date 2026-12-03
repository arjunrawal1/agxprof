#include <metal_stdlib>
using namespace metal;

struct RMSNormParams {
    uint cols;
    float eps;
};

// LLM inference RMSNorm: one threadgroup per row using float4 vectorized loads
// and two-stage simd_sum + threadgroup memory reduction.
kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RMSNormParams& params [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgIdx [[simdgroup_index_in_threadgroup]],
    uint numSGs [[simdgroups_per_threadgroup]]
) {
    threadgroup float partialSums[32];

    uint cols = params.cols;
    uint cols4 = cols >> 2u;
    device const float4* rowIn = reinterpret_cast<device const float4*>(x + row * cols);
    device const float4* w4 = reinterpret_cast<device const float4*>(weight);
    device float4* rowOut = reinterpret_cast<device float4*>(y + row * cols);

    float sumSq = 0.0f;
    for (uint i = lid; i < cols4; i += tgSize) {
        float4 v = rowIn[i];
        sumSq += dot(v, v);
    }

    float sgSum = simd_sum(sumSq);
    if (lane == 0u) {
        partialSums[sgIdx] = sgSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float totalSq = (lid < numSGs) ? partialSums[lid] : 0.0f;
    totalSq = simd_sum(totalSq);
    if (lid == 0u) {
        partialSums[0] = rsqrt(totalSq / float(cols) + params.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float invRMS = partialSums[0];
    for (uint i = lid; i < cols4; i += tgSize) {
        rowOut[i] = rowIn[i] * invRMS * w4[i];
    }
}
