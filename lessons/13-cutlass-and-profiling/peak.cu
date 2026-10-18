// Lesson 13: the speed of light. A kernel that does nothing but issue FP4 block-scaled MMAs
// back to back, from registers, with no memory traffic. Whatever TFLOPS this reaches is the
// most any GEMM can get on this GPU at the clock it runs at.
//
// nvcc -O3 -gencode arch=compute_121a,code=sm_121a -shared -Xcompiler -fPIC peak.cu -o libpeak.so
#include <cuda_runtime.h>
#include <stdint.h>

template <int SFV>
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                        uint32_t sfa, uint32_t sfb) {
  if constexpr (SFV == 16) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
  } else {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
  }
}

// CHAINS independent accumulators per warp, so the tensor core never waits for a previous result.
template <int SFV, int CHAINS>
__global__ void mma_peak_kernel(float* out, int iters, uint32_t seed) {
  uint32_t a[4] = {seed ^ 0x12345678u, seed ^ 0x2468ace0u, seed ^ 0x13579bdfu, seed ^ 0x0f0f0f0fu};
  uint32_t b[2] = {seed ^ 0x33333333u, seed ^ 0x55555555u};
  // scale = 1.0 in every byte: UE4M3 1.0 = 0x38, UE8M0 1.0 = 0x7f
  uint32_t sf = (SFV == 16) ? 0x38383838u : 0x7f7fu;
  float acc[CHAINS][4] = {};
  for (int i = 0; i < iters; ++i)
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) mma_fp4<SFV>(acc[c], a, b, sf, sf);
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < CHAINS; ++c) s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
  if (s == 1234.5f) out[0] = s;   // never true; stops the compiler from deleting the work
}

extern "C" int mma_peak(int sfv, int blocks, int threads, int iters, uint64_t out) {
  if (sfv == 16) mma_peak_kernel<16, 8><<<blocks, threads>>>((float*)out, iters, 0x9e3779b9u);
  else mma_peak_kernel<32, 8><<<blocks, threads>>>((float*)out, iters, 0x9e3779b9u);
  return (int)cudaGetLastError();
}
// FLOPs per launch = blocks * (threads / 32) * iters * 8 chains * (2 * 16 * 8 * 64)
