#include <metal_stdlib>
using namespace metal;

struct AttnParams {
    uint seqLen;
    uint headDim;
    float scale;
};

// Minimal FlashAttention-style tiled online-softmax forward kernel (headDim = 64).
// Each threadgroup (128 threads = 4 simdgroups) processes 4 query rows concurrently (1 simdgroup per query row,
// each lane owning 2 head-dim elements -> zero private stack spills, simd_sum dot product, 8 KB TG memory).
// Launch: grid=(seqLen/4, numHeads, 1), tg=(128, 1, 1).
kernel void flash_attn_fwd_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant AttnParams& params [[buffer(4)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgIdx [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint Q_ROWS_PER_TG = 4;
    constexpr uint KV_BLOCK = 16;
    constexpr uint HEAD_DIM = 64; // 32 lanes x 2 floats/lane

    // 2 x 16 x 64 x 4B = 8 KB threadgroup memory (allows up to 4 resident TGs/core on 32 KB pool)
    threadgroup float Ktile[KV_BLOCK][HEAD_DIM];
    threadgroup float Vtile[KV_BLOCK][HEAD_DIM];

    uint headIdx = tgPos.y;
    uint qRow = tgPos.x * Q_ROWS_PER_TG + sgIdx;
    uint seqLen = params.seqLen;
    uint headBase = headIdx * seqLen * HEAD_DIM;

    uint d0 = lane * 2u;
    uint d1 = d0 + 1u;

    float q0 = (qRow < seqLen) ? Q[headBase + qRow * HEAD_DIM + d0] : 0.0f;
    float q1 = (qRow < seqLen) ? Q[headBase + qRow * HEAD_DIM + d1] : 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    float m_i = -1.0e20f;
    float l_i = 0.0f;

    // 128 threads cooperatively load 16x64 = 1024 floats (8 floats = 2 float4 per thread)
    uint loadRow = lid >> 3u;       // 0..15
    uint loadCol = (lid & 7u) * 8u; // 0, 8, ..., 56

    for (uint kvBase = 0; kvBase < seqLen; kvBase += KV_BLOCK) {
        uint kvRow = kvBase + loadRow;
        if (kvRow < seqLen) {
            device const float4* kSrc = reinterpret_cast<device const float4*>(K + headBase + kvRow * HEAD_DIM + loadCol);
            device const float4* vSrc = reinterpret_cast<device const float4*>(V + headBase + kvRow * HEAD_DIM + loadCol);
            threadgroup float4* kDst = reinterpret_cast<threadgroup float4*>(&Ktile[loadRow][loadCol]);
            threadgroup float4* vDst = reinterpret_cast<threadgroup float4*>(&Vtile[loadRow][loadCol]);
            kDst[0] = kSrc[0];
            kDst[1] = kSrc[1];
            vDst[0] = vSrc[0];
            vDst[1] = vSrc[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < KV_BLOCK; ++j) {
            float partial = fma(q0, Ktile[j][d0], q1 * Ktile[j][d1]);
            float score = simd_sum(partial) * params.scale;

            float mNew = max(m_i, score);
            float alpha = fast::exp(m_i - mNew);
            float p = fast::exp(score - mNew);
            l_i = l_i * alpha + p;

            o0 = fma(o0, alpha, p * Vtile[j][d0]);
            o1 = fma(o1, alpha, p * Vtile[j][d1]);
            m_i = mNew;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qRow < seqLen) {
        float invL = 1.0f / max(l_i, 1.0e-6f);
        O[headBase + qRow * HEAD_DIM + d0] = o0 * invL;
        O[headBase + qRow * HEAD_DIM + d1] = o1 * invL;
    }
}
