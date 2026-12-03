#include <metal_stdlib>
using namespace metal;

// Coalesced float4 vector addition — clean DRAM-bound baseline.
// Each thread reads 32 bytes (a, b) and writes 16 bytes (c) for 4 FLOPs (AI = 0.083 FLOP/B).
kernel void vector_add_f32(
    device const float4* a [[buffer(0)]],
    device const float4* b [[buffer(1)]],
    device float4* c [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    c[tid] = a[tid] + b[tid];
}
