// Lesson 12: the FP4 block-scaled tensor-core instruction on GB10 (sm_121a), called by hand.
//
//   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
//
// One warp (32 threads) multiplies a 16x64 FP4 tile of A by a 64x8 FP4 tile of B and adds the
// result to a 16x8 FP32 tile of C. The block scales go into the same instruction, so the tensor
// core applies them itself: NVFP4 = one UE4M3 scale per 16 values (4 per row of 64),
// MXFP4 = one UE8M0 (power of two) scale per 32 values (2 per row of 64).
//
// Build: nvcc -O3 -arch=sm_121a -shared -Xcompiler -fPIC fp4_mma.cu -o libfp4mma.so
// Called from run.py through ctypes. All matrices are row-major and "K-major":
//   A [M, K/2] bytes (2 FP4 per byte, low nibble first), B [N, K/2] bytes, C = A @ B^T.
//   SA [M, K/SFV] scale bytes, SB [N, K/SFV] scale bytes (SFV = 16 for NVFP4, 32 for MXFP4).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// ---------------------------------------------------------------------------------------------
// The instruction. d += a*b with block scales. sfa/sfb hold this thread's scale bytes.
// The two 16-bit zeros after each scale register are the "byte-id" and "thread-id" selectors:
// they say which bytes / which threads of each quad supply the scales. Zero = the default layout.
// ---------------------------------------------------------------------------------------------
template <int SFV>
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                        uint32_t sfa, uint32_t sfb) {
  if constexpr (SFV == 16) {   // NVFP4
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
  } else {                     // MXFP4
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
  }
}

// Read SFV-dependent scale bytes for one 64-wide k-step: 4 bytes (NVFP4) or 2 bytes (MXFP4).
template <int SFV>
__device__ __forceinline__ uint32_t load_scales(const uint8_t* p) {
  if constexpr (SFV == 16) return *reinterpret_cast<const uint32_t*>(p);
  else return *reinterpret_cast<const uint16_t*>(p);
}

// ---------------------------------------------------------------------------------------------
// Part 1: ONE instruction, ONE warp. Shows exactly which thread holds which values.
//   lane = 4*g + t   (g = "group" 0..7, t = "thread in group" 0..3)
//   A regs: a0 = row g,   k = 8t..8t+7     a1 = row g+8, same k
//           a2 = row g,   k = 32+8t..+7    a3 = row g+8, same k       (8 FP4 = 4 bytes per reg)
//   B regs: b0 = col g,   k = 8t..8t+7     b1 = col g,   k = 32+8t..+7
//   C regs: c0,c1 = row g, cols 2t,2t+1    c2,c3 = row g+8, same cols
//   scales: A: lane with t=0 -> row g, t=1 -> row g+8 (t=2,3 ignored), one byte per k-block
//           B: lane with t=0 -> col g (t=1..3 ignored)
// ---------------------------------------------------------------------------------------------
template <int SFV>
__global__ void single_mma_kernel(const uint8_t* A, const uint8_t* B, const uint8_t* SA, const uint8_t* SB,
                                  float* D) {
  constexpr int NSF = 64 / SFV;                 // scales per row of 64 values
  int lane = threadIdx.x, g = lane / 4, t = lane % 4;
  uint32_t a[4], b[2];
  auto ld = [](const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); };
  a[0] = ld(A + g * 32 + t * 4);
  a[1] = ld(A + (g + 8) * 32 + t * 4);
  a[2] = ld(A + g * 32 + 16 + t * 4);
  a[3] = ld(A + (g + 8) * 32 + 16 + t * 4);
  b[0] = ld(B + g * 32 + t * 4);
  b[1] = ld(B + g * 32 + 16 + t * 4);
  uint32_t sfa = load_scales<SFV>(SA + (g + 8 * (t & 1)) * NSF);
  uint32_t sfb = load_scales<SFV>(SB + g * NSF);
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  mma_fp4<SFV>(d, a, b, sfa, sfb);
  D[g * 8 + 2 * t] = d[0];
  D[g * 8 + 2 * t + 1] = d[1];
  D[(g + 8) * 8 + 2 * t] = d[2];
  D[(g + 8) * 8 + 2 * t + 1] = d[3];
}

// ---------------------------------------------------------------------------------------------
// Part 2: a tiled GEMM built from that instruction.
//   Block tile 128x128, k-tile 128 values (64 bytes), 8 warps each computing 64x32,
//   = 4x4 instructions per 64-wide k-step. Tiles stream into shared memory with cp.async
//   in a STAGES-deep pipeline, so loads of tile k+1.. overlap the maths on tile k.
// ---------------------------------------------------------------------------------------------
constexpr int BM = 128, BN = 128, BK = 128;   // BK counted in FP4 values
constexpr int BKB = BK / 2;                   // 64 bytes per row per k-tile
constexpr int LDS = BKB + 16;                 // padded smem row: 80 B -> no bank conflicts on fragment loads
constexpr int WM = 64, WN = 32, MI = WM / 16, NI = WN / 8;

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
template <int BYTES>
__device__ __forceinline__ void cp_async_small(void* smem, const void* gmem) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(s), "l"(gmem), "n"(BYTES));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

template <int SFV>
struct Smem {
  static constexpr int SFB = BK / SFV;         // scale bytes per row per k-tile (8 or 4)
  uint8_t a[BM * LDS];
  uint8_t b[BN * LDS];
  uint8_t sa[BM * SFB];
  uint8_t sb[BN * SFB];
};

// ldmatrix.x4: each of the 4 groups of 8 lanes passes the address of one 16-byte row; every lane gets
// back 4 registers. For FP4 data that is exactly the A fragment above (row g, bytes 4t..4t+3), so one
// instruction replaces four 32-bit shared-memory loads.
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

// VERSION 1 = plain 32-bit shared loads, blocks launched in row order
// VERSION 2 = + ldmatrix for the A and B fragments
// VERSION 3 = + "swizzled" block order: groups of 8 block-rows walk the columns together, so the
//             B tiles they share are still in L2 when the next block needs them
template <int SFV, int STAGES, int VERSION>
__global__ void __launch_bounds__(256)
gemm_fp4_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
                const uint8_t* __restrict__ SA, const uint8_t* __restrict__ SB,
                __nv_bfloat16* __restrict__ C, int M, int N, int K, float alpha) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  using S = Smem<SFV>;
  S* sm = reinterpret_cast<S*>(smem_raw);
  constexpr int SFB = S::SFB;

  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  int bx = blockIdx.x, by = blockIdx.y;
  if constexpr (VERSION >= 3) {               // block swizzle (GROUP = 8 block rows)
    const int GROUP = 8, nbx = gridDim.x, nby = gridDim.y;
    int id = by * nbx + bx;
    int group = id / (GROUP * nbx), first = group * GROUP;
    int rows = min(nby - first, GROUP);
    by = first + (id % (GROUP * nbx)) % rows;
    bx = (id % (GROUP * nbx)) / rows;
  }
  const int bm = by * BM, bn = bx * BN;
  const int KB = K / 2, KS = K / SFV, KT = K / BK;

  auto load_tile = [&](int stage, int kt) {
    S& s = sm[stage];
#pragma unroll
    for (int i = 0; i < 2; ++i) {             // 512 16-byte chunks each for A and B
      int c = tid + i * 256, row = c / 4, col = (c % 4) * 16;
      cp_async16(&s.a[row * LDS + col], A + (size_t)(bm + row) * KB + kt * BKB + col);
      cp_async16(&s.b[row * LDS + col], B + (size_t)(bn + row) * KB + kt * BKB + col);
    }
    if (tid < 128) cp_async_small<SFB>(&s.sa[tid * SFB], SA + (size_t)(bm + tid) * KS + kt * SFB);
    else cp_async_small<SFB>(&s.sb[(tid - 128) * SFB], SB + (size_t)(bn + tid - 128) * KS + kt * SFB);
  };

  float acc[MI][NI][4] = {};
  const int wm = (warp / 4) * WM, wn = (warp % 4) * WN;
  // ldmatrix addressing: lanes 0-7 -> rows 0-7 (bytes 0-15), 8-15 -> rows 8-15, 16-23 -> rows 0-7
  // (bytes 16-31), 24-31 -> rows 8-15 (bytes 16-31). That yields a0, a1, a2, a3 in order.
  const int lm_row = (lane % 8) + ((lane / 8) % 2) * 8, lm_col = (lane / 16) * 16;
  // for B (8 rows per fragment) one x4 covers two n-fragments: lanes 0-7 b0 of ni, 8-15 b1 of ni,
  // 16-23 b0 of ni+1, 24-31 b1 of ni+1
  const int lb_row = (lane % 8) + (lane / 16) * 8, lb_col = ((lane / 8) % 2) * 16;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_tile(s, s);
    cp_async_commit();
  }

  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    int next = kt + STAGES - 1;
    if (next < KT) load_tile(next % STAGES, next);
    cp_async_commit();

    const S& s = sm[kt % STAGES];
#pragma unroll
    for (int ks = 0; ks < BK / 64; ++ks) {    // two 64-wide k-steps per tile
      uint32_t a[MI][4], b[NI][2], sfa[MI], sfb[NI];
      const int off = ks * 32 + t * 4;        // byte offset of this thread's 8 values
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        if constexpr (VERSION >= 2) {
          ldmatrix_x4(a[mi], &s.a[(wm + mi * 16 + lm_row) * LDS + ks * 32 + lm_col]);
        } else {
          const uint8_t* p = &s.a[(wm + mi * 16 + g) * LDS + off];
          a[mi][0] = *reinterpret_cast<const uint32_t*>(p);
          a[mi][1] = *reinterpret_cast<const uint32_t*>(p + 8 * LDS);
          a[mi][2] = *reinterpret_cast<const uint32_t*>(p + 16);
          a[mi][3] = *reinterpret_cast<const uint32_t*>(p + 8 * LDS + 16);
        }
        sfa[mi] = load_scales<SFV>(&s.sa[(wm + mi * 16 + g + 8 * (t & 1)) * SFB + ks * (64 / SFV)]);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        if constexpr (VERSION >= 2) {
          if (ni % 2 == 0) {
            uint32_t r[4];
            ldmatrix_x4(r, &s.b[(wn + ni * 8 + lb_row) * LDS + ks * 32 + lb_col]);
            b[ni][0] = r[0]; b[ni][1] = r[1]; b[ni + 1][0] = r[2]; b[ni + 1][1] = r[3];
          }
        } else {
          const uint8_t* p = &s.b[(wn + ni * 8 + g) * LDS + off];
          b[ni][0] = *reinterpret_cast<const uint32_t*>(p);
          b[ni][1] = *reinterpret_cast<const uint32_t*>(p + 16);
        }
        sfb[ni] = load_scales<SFV>(&s.sb[(wn + ni * 8 + g) * SFB + ks * (64 / SFV)]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) mma_fp4<SFV>(acc[mi][ni], a[mi], b[ni], sfa[mi], sfb[ni]);
    }
  }

  // epilogue: multiply by the per-tensor scale, convert to BF16, store
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      int row = bm + wm + mi * 16 + g, col = bn + wn + ni * 8 + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&C[(size_t)row * N + col]) =
          __floats2bfloat162_rn(acc[mi][ni][0] * alpha, acc[mi][ni][1] * alpha);
      *reinterpret_cast<__nv_bfloat162*>(&C[(size_t)(row + 8) * N + col]) =
          __floats2bfloat162_rn(acc[mi][ni][2] * alpha, acc[mi][ni][3] * alpha);
    }
}

// ---------------------------------------------------------------------------------------------
// C entry points for ctypes. Pointers are device addresses (torch.Tensor.data_ptr()).
// ---------------------------------------------------------------------------------------------
template <int SFV, int STAGES, int VERSION>
static int launch(uint64_t A, uint64_t B, uint64_t SA, uint64_t SB, uint64_t C, int M, int N, int K, float alpha) {
  if (M % BM || N % BN || K % BK) return -1;
  size_t smem = sizeof(Smem<SFV>) * STAGES;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(gemm_fp4_kernel<SFV, STAGES, VERSION>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    configured = true;
  }
  dim3 grid(N / BN, M / BM);
  gemm_fp4_kernel<SFV, STAGES, VERSION><<<grid, 256, smem>>>((const uint8_t*)A, (const uint8_t*)B, (const uint8_t*)SA,
                                                              (const uint8_t*)SB, (__nv_bfloat16*)C, M, N, K, alpha);
  return (int)cudaGetLastError();
}

template <int SFV, int VERSION>
static int launch_stages(int stages, uint64_t A, uint64_t B, uint64_t SA, uint64_t SB, uint64_t C, int M, int N, int K, float alpha) {
  if (stages == 2) return launch<SFV, 2, VERSION>(A, B, SA, SB, C, M, N, K, alpha);
  if (stages == 3) return launch<SFV, 3, VERSION>(A, B, SA, SB, C, M, N, K, alpha);
  if (stages == 4) return launch<SFV, 4, VERSION>(A, B, SA, SB, C, M, N, K, alpha);
  return -2;
}

template <int SFV>
static int launch_version(int version, int stages, uint64_t A, uint64_t B, uint64_t SA, uint64_t SB, uint64_t C, int M, int N, int K, float alpha) {
  if (version == 1) return launch_stages<SFV, 1>(stages, A, B, SA, SB, C, M, N, K, alpha);
  if (version == 2) return launch_stages<SFV, 2>(stages, A, B, SA, SB, C, M, N, K, alpha);
  if (version == 3) return launch_stages<SFV, 3>(stages, A, B, SA, SB, C, M, N, K, alpha);
  return -3;
}

extern "C" {

int single_mma(int sfv, uint64_t A, uint64_t B, uint64_t SA, uint64_t SB, uint64_t D) {
  if (sfv == 16)
    single_mma_kernel<16><<<1, 32>>>((const uint8_t*)A, (const uint8_t*)B, (const uint8_t*)SA, (const uint8_t*)SB, (float*)D);
  else
    single_mma_kernel<32><<<1, 32>>>((const uint8_t*)A, (const uint8_t*)B, (const uint8_t*)SA, (const uint8_t*)SB, (float*)D);
  return (int)cudaGetLastError();
}

int gemm_fp4(int sfv, int version, int stages, uint64_t A, uint64_t B, uint64_t SA, uint64_t SB, uint64_t C,
             int M, int N, int K, float alpha) {
  if (sfv == 16) return launch_version<16>(version, stages, A, B, SA, SB, C, M, N, K, alpha);
  return launch_version<32>(version, stages, A, B, SA, SB, C, M, N, K, alpha);
}

}  // extern "C"
