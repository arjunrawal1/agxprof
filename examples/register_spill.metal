#include <metal_stdlib>
using namespace metal;

// Demonstrates thread-private stack spilling in LLVM AIR (alloca + addrspace(0) load/store).
// Dynamically indexing a thread-local array prevents scalarization into registers and forces
// private stack traffic, capping occupancy and slashing throughput.
kernel void register_spill_f32(
    device const float* inp [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& mask [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    float localHist[32];
    for (uint i = 0; i < 32u; ++i) {
        localHist[i] = inp[(tid + i) & mask] * float(i + 1u);
    }

    float acc = 0.0f;
    for (uint step = 0; step < 32u; ++step) {
        uint dynIdx = (uint(abs(inp[(tid + step) & mask]) * 31.0f) + step) & 31u;
        localHist[dynIdx] = fma(localHist[dynIdx], 0.99f, 0.01f * float(step));
        acc += localHist[dynIdx];
    }
    out[tid] = acc;
}
