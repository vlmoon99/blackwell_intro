// Lesson 11: tensor cores by hand on GB10 (sm_121).
// C[M,N] (FP32) = A[M,K] @ B[N,K]^T, with A and B in BF16 (or FP8 E4M3). "TN" layout: both
// operands are K-major, which is what the tensor cores want (lesson 04).
//
// Kernels:
//   1_wmma_naive      WMMA API, fragments loaded straight from global memory
//   2_wmma_smem       WMMA API + 128x128 shared-memory tiles
//   3_mma_ldmatrix    inline PTX mma.sync m16n8k16 + ldmatrix, cp.async loads, 1 stage
//   4_mma_pipelined   same, 2-stage cp.async double buffering (load tile t+1 while computing t)
//   (SWEEP=1 also runs 3- and 4-stage pipelines: deeper, but fewer blocks fit per SM)
//   5_mma_swizzled    same + grouped ("swizzled") block order, so A/B panels are reused from L2
//   6_mma_fp8         same kernel with FP8 E4M3 inputs: mma.sync m16n8k32 .e4m3
// Each is checked against cuBLAS (BF16 inputs, FP32 accumulate).
//
// Build: nvcc -O3 -arch=sm_121a -o hgemm hgemm.cu -lcublas
// Run:   ./hgemm 4096
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <cublas_v2.h>

using namespace nvcuda;
typedef __nv_bfloat16 bf16;
typedef __nv_fp8_e4m3 fp8;

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1); } } while (0)

// ---------------------------------------------------------------------------------------------
// 1. WMMA, naive. A block of 4 warps covers a 16x64 strip of C; each warp owns one 16x16 tile
//    and walks along K, loading 16x16 fragments directly from global memory.
__global__ void k1_wmma_naive(int M, int N, int K, const bf16* A, const bf16* B, float* C) {
    int warp = threadIdx.x / 32;
    int row = blockIdx.y * 16;
    int col = blockIdx.x * 64 + warp * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;  // B[N][K] = B^T col-major
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a, A + (size_t)row * K + k, K);
        wmma::load_matrix_sync(b, B + (size_t)col * K + k, K);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(C + (size_t)row * N + col, c, N, wmma::mem_row_major);
}

// 2. WMMA + shared memory. A block (8 warps) computes a 128x128 tile of C. Each K step loads a
//    128x32 tile of A and of B into shared memory once; each warp then computes a 64x32 piece
//    (4x2 fragments). Rows are padded from 32 to 40 elements to avoid bank conflicts.
constexpr int BM = 128, BN = 128, PAD = 8;
__global__ void __launch_bounds__(256) k2_wmma_smem(int M, int N, int K, const bf16* A, const bf16* B, float* C) {
    constexpr int BK = 32, LD = BK + PAD;
    __shared__ __align__(128) bf16 As[BM][LD];
    __shared__ __align__(128) bf16 Bs[BN][LD];
    int tid = threadIdx.x, warp = tid / 32;
    int wm = warp / 4, wn = warp % 4;  // 2 x 4 warps
    int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a[4];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < BM * BK / 8; i += 256) {  // 16-byte chunks: 8 bf16 each
            int r = i / (BK / 8), cc = (i % (BK / 8)) * 8;
            *reinterpret_cast<uint4*>(&As[r][cc]) = *reinterpret_cast<const uint4*>(&A[(size_t)(bm + r) * K + k0 + cc]);
            *reinterpret_cast<uint4*>(&Bs[r][cc]) = *reinterpret_cast<const uint4*>(&B[(size_t)(bn + r) * K + k0 + cc]);
        }
        __syncthreads();
        for (int kk = 0; kk < BK; kk += 16) {
            for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(a[i], &As[wm * 64 + i * 16][kk], LD);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Bs[wn * 32 + j * 16][kk], LD);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(C + (size_t)(bm + wm * 64 + i * 16) * N + bn + wn * 32 + j * 16, c[i][j], N,
                                    wmma::mem_row_major);
}

// ---------------------------------------------------------------------------------------------
// 3-5. Raw PTX. The kernel works in BYTES so one template serves BF16 (k16 per mma) and FP8
// (k32 per mma): a shared-memory row holds 64 bytes of K (32 BF16 or 64 FP8 values), padded to 80.
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N_)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <bool FP8>
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    if constexpr (FP8) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

// ROWB = bytes of K per shared-memory tile row (64 -> 32 BF16 values), padded by 16 bytes so the
// 8 row addresses of one ldmatrix land in different banks.
// STAGES = how many K tiles are in flight: 1 = load, wait, compute (no overlap);
// 2+ = cp.async pipeline (tiles t+1 .. t+STAGES-1 load while tile t is computed).
template <int STAGES, bool FP8, int ROWB, bool SWIZZLE>
__global__ void __launch_bounds__(256) k_mma(int M, int N, int K, const uint8_t* A, const uint8_t* B, float* C) {
    constexpr int ES = FP8 ? 1 : 2;          // element size in bytes
    constexpr int LDB = ROWB + 16;
    constexpr int TILE = 128 * LDB;          // bytes per operand tile
    extern __shared__ __align__(128) uint8_t smem[];   // [STAGES][2][TILE]
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / 4, wn = warp % 4;  // 2 x 4 warps, each owns 64 x 32 of C
    int bmi = blockIdx.y, bni = blockIdx.x;
    if constexpr (SWIZZLE) {
        // Grouped block order: blocks launched close together work on GROUP neighbouring row
        // panels of A and the same few column panels of B, so those panels stay in the L2 cache.
        constexpr int GROUP = 8;
        int pid = blockIdx.y * gridDim.x + blockIdx.x;
        int perGroup = GROUP * gridDim.x;
        int first = (pid / perGroup) * GROUP;
        int gsize = min((int)gridDim.y - first, GROUP);
        bmi = first + (pid % perGroup) % gsize;
        bni = (pid % perGroup) / gsize;
    }
    const int bm = bmi * 128, bn = bni * 128;
    const size_t rowBytes = (size_t)K * ES;
    const int nTiles = (int)(rowBytes / ROWB);

    auto load_tile = [&](int stage, int t) {
        uint8_t* sa = smem + (size_t)stage * 2 * TILE;
        uint8_t* sb = sa + TILE;
        for (int i = tid; i < 128 * (ROWB / 16); i += 256) {   // 16-byte chunks
            int r = i / (ROWB / 16), cb = (i % (ROWB / 16)) * 16;
            cp_async16(smem_u32(sa + r * LDB + cb), A + (bm + r) * rowBytes + (size_t)t * ROWB + cb);
            cp_async16(smem_u32(sb + r * LDB + cb), B + (bn + r) * rowBytes + (size_t)t * ROWB + cb);
        }
    };

    float acc[4][4][4] = {};
    auto compute = [&](int stage) {
        const uint8_t* As = smem + (size_t)stage * 2 * TILE;
        const uint8_t* Bs = As + TILE;
        #pragma unroll
        for (int ks = 0; ks < ROWB; ks += 32) {   // 32 bytes of K per mma: k16 BF16 or k32 FP8
            uint32_t a[4][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r = wm * 64 + mi * 16 + (lane % 16);
                ldmatrix_x4(smem_u32(As + r * LDB + ks + (lane / 16) * 16), a[mi][0], a[mi][1], a[mi][2], a[mi][3]);
            }
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {      // one ldmatrix.x4 = two n8 tiles of B
                int r = wn * 32 + nj * 16 + (lane % 8) + (lane / 16) * 8;
                ldmatrix_x4(smem_u32(Bs + r * LDB + ks + ((lane / 8) % 2) * 16),
                            b[2 * nj][0], b[2 * nj][1], b[2 * nj + 1][0], b[2 * nj + 1][1]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) mma<FP8>(acc[mi][ni], a[mi], b[ni][0], b[ni][1]);
        }
    };

    if constexpr (STAGES == 1) {
        for (int t = 0; t < nTiles; ++t) {
            load_tile(0, t);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
            compute(0);
            __syncthreads();
        }
    } else {
        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {     // prologue: fill the pipeline
            if (s < nTiles) load_tile(s, s);
            cp_async_commit();
        }
        for (int t = 0; t < nTiles; ++t) {
            cp_async_wait<STAGES - 2>();           // tile t has landed
            __syncthreads();                       // ...for every thread; and stage (t-1) is free
            int nxt = t + STAGES - 1;
            if (nxt < nTiles) load_tile(nxt % STAGES, nxt);
            cp_async_commit();
            compute(t % STAGES);
        }
    }
    // Accumulator layout: c0,c1 -> (row g, cols 2t, 2t+1); c2,c3 -> (row g+8, same cols)
    const int g = lane / 4, tq = lane % 4;
    for (int mi = 0; mi < 4; ++mi)
        for (int ni = 0; ni < 4; ++ni) {
            int r = bm + wm * 64 + mi * 16 + g, c = bn + wn * 32 + ni * 8 + 2 * tq;
            *reinterpret_cast<float2*>(&C[(size_t)r * N + c]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(&C[(size_t)(r + 8) * N + c]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
        }
}

template <int STAGES, bool FP8, int ROWB, bool SWIZZLE = false>
static void launch_mma(int M, int N, int K, const void* A, const void* B, float* C) {
    constexpr int SMEM = STAGES * 2 * 128 * (ROWB + 16);
    static bool configured = false;
    if (!configured) {  // more than 48 KB of shared memory needs an explicit opt-in
        CK(cudaFuncSetAttribute(k_mma<STAGES, FP8, ROWB, SWIZZLE>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        int blocks = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_mma<STAGES, FP8, ROWB, SWIZZLE>, 256, SMEM));
        printf("OCCUPANCY stages=%d rowbytes=%d fp8=%d swizzle=%d smem=%d blocks_per_SM=%d\n", STAGES, ROWB, (int)FP8, (int)SWIZZLE, SMEM, blocks);
        configured = true;
    }
    k_mma<STAGES, FP8, ROWB, SWIZZLE><<<dim3(N / 128, M / 128), 256, SMEM>>>(M, N, K, (const uint8_t*)A, (const uint8_t*)B, C);
}

// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float hash_uniform(size_t i, uint32_t seed) {
    uint32_t x = (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 32) ^ seed * 0x9E3779B9u;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return (x >> 8) * (1.f / 16777216.f) * 2.f - 1.f;  // [-1, 1)
}
// Fills a BF16 matrix and its FP8 copy. The BF16 "fp8ref" copy holds exactly the FP8 values
// (every E4M3 value is representable in BF16), so cuBLAS BF16 on it is a reference for the FP8 kernel.
__global__ void init(size_t n, uint32_t seed, bf16* x, fp8* x8, bf16* x8ref) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = hash_uniform(i, seed);
        x[i] = __float2bfloat16(v);
        fp8 q = fp8(v);
        x8[i] = q;
        x8ref[i] = __float2bfloat16(float(q));
    }
}
__global__ void max_err(size_t n, const float* c, const float* ref, unsigned* out) {
    float md = 0, mr = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        md = fmaxf(md, fabsf(c[i] - ref[i]));
        mr = fmaxf(mr, fabsf(ref[i]));
    }
    atomicMax(&out[0], __float_as_uint(md));  // non-negative floats order like unsigned ints
    atomicMax(&out[1], __float_as_uint(mr));
}

template <typename F>
static float time_ms(F launch) {
    cudaEvent_t s, e;
    CK(cudaEventCreate(&s));
    CK(cudaEventCreate(&e));
    launch();
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(s));
    launch();
    CK(cudaEventRecord(e));
    CK(cudaEventSynchronize(e));
    float one;
    CK(cudaEventElapsedTime(&one, s, e));
    int iters = (int)fmax(3, fmin(200, 1500.0 / fmax(one, 1e-3)));
    CK(cudaEventRecord(s));
    for (int i = 0; i < iters; ++i) launch();
    CK(cudaEventRecord(e));
    CK(cudaEventSynchronize(e));
    float ms;
    CK(cudaEventElapsedTime(&ms, s, e));
    CK(cudaGetLastError());
    return ms / iters;
}

int main(int argc, char** argv) {
    const int S = argc > 1 ? atoi(argv[1]) : 4096;
    const int M = S, N = S, K = S;
    size_t nA = (size_t)M * K, nB = (size_t)N * K, nC = (size_t)M * N;
    bf16 *A, *B, *A8r, *B8r;
    fp8 *A8, *B8;
    float *C, *Ref, *Ref8;
    unsigned* dErr;
    CK(cudaMalloc(&A, nA * 2)); CK(cudaMalloc(&B, nB * 2));
    CK(cudaMalloc(&A8r, nA * 2)); CK(cudaMalloc(&B8r, nB * 2));
    CK(cudaMalloc(&A8, nA)); CK(cudaMalloc(&B8, nB));
    CK(cudaMalloc(&C, nC * 4)); CK(cudaMalloc(&Ref, nC * 4)); CK(cudaMalloc(&Ref8, nC * 4));
    CK(cudaMalloc(&dErr, 8));
    init<<<1024, 256>>>(nA, 1, A, A8, A8r);
    init<<<1024, 256>>>(nB, 2, B, B8, B8r);
    CK(cudaDeviceSynchronize());

    double flops = 2.0 * M * N * (double)K;
    cublasHandle_t h;
    cublasCreate(&h);
    const float one = 1.f, zero = 0.f;
    // Row-major C[M,N] = A[M,K] @ B[N,K]^T  ==  column-major C^T = B @ A^T  ->  op(B)=T, op(A)=N
    auto gemm_ref = [&](const bf16* a, const bf16* b, float* c) {
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, b, CUDA_R_16BF, K, a, CUDA_R_16BF, K, &zero, c,
                     CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    };
    float ms = time_ms([&] { gemm_ref(A, B, Ref); });
    printf("RESULT cuBLAS_bf16 %d %.3f %.2f 0\n", S, ms, flops / ms / 1e9);
    gemm_ref(A8r, B8r, Ref8);
    CK(cudaDeviceSynchronize());

    auto check = [&](const char* name, const float* ref, auto launch) {
        CK(cudaMemset(C, 0, nC * 4));
        float t = time_ms(launch);
        CK(cudaMemset(dErr, 0, 8));
        max_err<<<1024, 256>>>(nC, C, ref, dErr);
        unsigned e[2];
        CK(cudaMemcpy(e, dErr, 8, cudaMemcpyDeviceToHost));
        float md, mr;
        memcpy(&md, &e[0], 4);
        memcpy(&mr, &e[1], 4);
        printf("RESULT %s %d %.3f %.2f %.2e\n", name, S, t, flops / t / 1e9, md / mr);
        fflush(stdout);
    };
    dim3 grid(N / 128, M / 128);
    if (S <= 4096)  // the naive kernel is slow; skip it at 8192
        check("1_wmma_naive", Ref, [&] { k1_wmma_naive<<<dim3(N / 64, M / 16), 128>>>(M, N, K, A, B, C); });
    check("2_wmma_smem", Ref, [&] { k2_wmma_smem<<<grid, 256>>>(M, N, K, A, B, C); });
    const char* sweep = getenv("SWEEP");
    if (sweep) {  // pipeline-depth / tile-depth sweep used to choose kernel 4
        check("mma_s2_k64B", Ref, [&] { launch_mma<2, false, 64>(M, N, K, A, B, C); });
        check("mma_s3_k64B", Ref, [&] { launch_mma<3, false, 64>(M, N, K, A, B, C); });
        check("mma_s4_k64B", Ref, [&] { launch_mma<4, false, 64>(M, N, K, A, B, C); });
        check("mma_s2_k128B", Ref, [&] { launch_mma<2, false, 128>(M, N, K, A, B, C); });
    }
    check("3_mma_ldmatrix", Ref, [&] { launch_mma<1, false, 64>(M, N, K, A, B, C); });
    check("4_mma_pipelined", Ref, [&] { launch_mma<2, false, 64>(M, N, K, A, B, C); });
    check("5_mma_swizzled", Ref, [&] { launch_mma<2, false, 64, true>(M, N, K, A, B, C); });
    check("6_mma_fp8", Ref8, [&] { launch_mma<2, true, 64, true>(M, N, K, A8, B8, C); });

    cublasDestroy(h);
    return 0;
}
