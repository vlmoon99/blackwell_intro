// Which tensor-core instruction families does the compiler accept for each GPU?
// Compiled (not run) by run.py for sm_121a (GB10), sm_120a (RTX 50), sm_100a (B200), sm_90a (H100).
#include <cstdint>

#if defined(PROBE_TCGEN05)
// Blackwell datacenter (B200): tensor memory (TMEM) allocation, used by tcgen05.mma
__global__ void probe(uint32_t* out) {
    __shared__ uint32_t slot;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&slot));
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" ::"r"(addr));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    out[0] = slot;
}
#elif defined(PROBE_WGMMA)
// Hopper (H100): warpgroup-level async MMA
__global__ void probe(uint32_t* out) {
    asm volatile("wgmma.fence.sync.aligned;");
    out[0] = 1;
}
#elif defined(PROBE_MMA_FP8)
// Warp-level MMA with FP8 inputs (Ada, Hopper, Blackwell)
__global__ void probe(float* out, uint32_t a, uint32_t b) {
    float c[4] = {0, 0, 0, 0};
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a), "r"(b));
    out[0] = c[0];
}
#else
// Warp-level MMA with BF16 inputs (Ampere and newer)
__global__ void probe(float* out, uint32_t a, uint32_t b) {
    float c[4] = {0, 0, 0, 0};
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a), "r"(b));
    out[0] = c[0];
}
#endif
