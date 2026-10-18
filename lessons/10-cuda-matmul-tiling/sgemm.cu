// Lesson 10: FP32 matmul (SGEMM) in CUDA C++, from naive to tiled.
// C = A @ B, all N x N, row-major, FP32. Each kernel is checked against cuBLAS.
//
// Build:  nvcc -O3 -arch=sm_121 -o sgemm sgemm.cu -lcublas
// Run:    ./sgemm 4096
// Output: one "RESULT <name> <ms> <GFLOPS> <max rel err>" line per kernel.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1); } } while (0)

// ---------------------------------------------------------------------------------------------
// 1. Naive: one thread = one output. threadIdx.x picks the ROW, so the 32 threads of a warp
//    read 32 different rows of A (far apart in memory) -> uncoalesced loads.
__global__ void k1_naive(int N, const float* A, const float* B, float* C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < N && col < N) {
        float acc = 0.f;
        for (int k = 0; k < N; ++k) acc += A[row * N + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

// 2. Coalesced: threadIdx.x picks the COLUMN. Neighbouring threads now read neighbouring
//    elements of B and write neighbouring elements of C: one wide memory transaction per warp.
__global__ void k2_coalesced(int N, const float* A, const float* B, float* C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < N && col < N) {
        float acc = 0.f;
        for (int k = 0; k < N; ++k) acc += A[row * N + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

// 3. Shared-memory tiling: a 32x32 block loads a 32x32 tile of A and of B into shared memory
//    once, then every thread reuses it 32 times.
constexpr int T = 32;
__global__ void k3_smem(int N, const float* A, const float* B, float* C) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * T + ty, col = blockIdx.x * T + tx;
    float acc = 0.f;
    for (int t = 0; t < N; t += T) {
        As[ty][tx] = A[row * N + t + tx];
        Bs[ty][tx] = B[(t + ty) * N + col];
        __syncthreads();
        for (int k = 0; k < T; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[row * N + col] = acc;
}

// 4. 1-D register blocking: each thread computes TM=8 outputs in a column. One value of B
//    loaded from shared memory is reused 8 times from a register.
template <int BM, int BN, int BK, int TM>
__global__ void k4_blocktile1d(int N, const float* A, const float* B, float* C) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    const int threadCol = threadIdx.x % BN;
    const int threadRow = threadIdx.x / BN;
    A += blockIdx.y * BM * N;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;
    const int innerColA = threadIdx.x % BK, innerRowA = threadIdx.x / BK;
    const int innerColB = threadIdx.x % BN, innerRowB = threadIdx.x / BN;
    float res[TM] = {0.f};
    for (int bk = 0; bk < N; bk += BK) {
        As[innerRowA * BK + innerColA] = A[innerRowA * N + innerColA];
        Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
        __syncthreads();
        A += BK;
        B += BK * N;
        for (int dot = 0; dot < BK; ++dot) {
            float b = Bs[dot * BN + threadCol];
            for (int r = 0; r < TM; ++r) res[r] += As[(threadRow * TM + r) * BK + dot] * b;
        }
        __syncthreads();
    }
    for (int r = 0; r < TM; ++r) C[(threadRow * TM + r) * N + threadCol] = res[r];
}

// 5. 2-D register blocking: each thread computes an 8x8 block of C (an outer product of 8
//    values of A and 8 values of B per k step: 16 loads for 64 FMAs).
template <int BM, int BN, int BK, int TM, int TN>
__global__ void k5_blocktile2d(int N, const float* A, const float* B, float* C) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    constexpr int NT = (BM / TM) * (BN / TN);
    const int threadCol = threadIdx.x % (BN / TN);
    const int threadRow = threadIdx.x / (BN / TN);
    A += blockIdx.y * BM * N;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;
    const int innerRowA = threadIdx.x / BK, innerColA = threadIdx.x % BK;
    const int innerRowB = threadIdx.x / BN, innerColB = threadIdx.x % BN;
    constexpr int strideA = NT / BK, strideB = NT / BN;
    float res[TM * TN] = {0.f};
    float regM[TM], regN[TN];
    for (int bk = 0; bk < N; bk += BK) {
        for (int o = 0; o < BM; o += strideA)
            As[(innerRowA + o) * BK + innerColA] = A[(innerRowA + o) * N + innerColA];
        for (int o = 0; o < BK; o += strideB)
            Bs[(innerRowB + o) * BN + innerColB] = B[(innerRowB + o) * N + innerColB];
        __syncthreads();
        A += BK;
        B += BK * N;
        for (int dot = 0; dot < BK; ++dot) {
            for (int i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + dot];
            for (int j = 0; j < TN; ++j) regN[j] = Bs[dot * BN + threadCol * TN + j];
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j) res[i * TN + j] += regM[i] * regN[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) C[(threadRow * TM + i) * N + threadCol * TN + j] = res[i * TN + j];
}

// 6. Vectorized: same as 5, but global loads/stores are 128-bit (float4), and the A tile is
//    stored transposed in shared memory so the inner loop can read it contiguously too.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void k6_vectorized(int N, const float* A, const float* B, float* C) {
    __shared__ __align__(16) float As[BK * BM];  // transposed: As[k][m]
    __shared__ __align__(16) float Bs[BK * BN];
    const int threadCol = threadIdx.x % (BN / TN);
    const int threadRow = threadIdx.x / (BN / TN);
    A += blockIdx.y * BM * N;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;
    const int innerRowA = threadIdx.x / (BK / 4), innerColA = threadIdx.x % (BK / 4);
    const int innerRowB = threadIdx.x / (BN / 4), innerColB = threadIdx.x % (BN / 4);
    float res[TM * TN] = {0.f};
    float regM[TM], regN[TN];
    for (int bk = 0; bk < N; bk += BK) {
        float4 t = reinterpret_cast<const float4*>(&A[innerRowA * N + innerColA * 4])[0];
        As[(innerColA * 4 + 0) * BM + innerRowA] = t.x;
        As[(innerColA * 4 + 1) * BM + innerRowA] = t.y;
        As[(innerColA * 4 + 2) * BM + innerRowA] = t.z;
        As[(innerColA * 4 + 3) * BM + innerRowA] = t.w;
        reinterpret_cast<float4*>(&Bs[innerRowB * BN + innerColB * 4])[0] =
            reinterpret_cast<const float4*>(&B[innerRowB * N + innerColB * 4])[0];
        __syncthreads();
        A += BK;
        B += BK * N;
        for (int dot = 0; dot < BK; ++dot) {
            for (int i = 0; i < TM; i += 4) {
                float4 v = reinterpret_cast<const float4*>(&As[dot * BM + threadRow * TM + i])[0];
                regM[i] = v.x; regM[i + 1] = v.y; regM[i + 2] = v.z; regM[i + 3] = v.w;
            }
            for (int j = 0; j < TN; j += 4) {
                float4 v = reinterpret_cast<const float4*>(&Bs[dot * BN + threadCol * TN + j])[0];
                regN[j] = v.x; regN[j + 1] = v.y; regN[j + 2] = v.z; regN[j + 3] = v.w;
            }
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j) res[i * TN + j] += regM[i] * regN[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; j += 4) {
            float4 v = make_float4(res[i * TN + j], res[i * TN + j + 1], res[i * TN + j + 2], res[i * TN + j + 3]);
            reinterpret_cast<float4*>(&C[(threadRow * TM + i) * N + threadCol * TN + j])[0] = v;
        }
}

// ---------------------------------------------------------------------------------------------
static float max_rel_err(const std::vector<float>& c, const std::vector<float>& ref) {
    double maxdiff = 0, maxref = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        maxdiff = fmax(maxdiff, fabs((double)c[i] - ref[i]));
        maxref = fmax(maxref, fabs((double)ref[i]));
    }
    return (float)(maxdiff / maxref);
}

template <typename F>
static float time_ms(F launch, double flops) {
    cudaEvent_t s, e;
    CK(cudaEventCreate(&s));
    CK(cudaEventCreate(&e));
    launch();  // warmup
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(s));
    launch();
    CK(cudaEventRecord(e));
    CK(cudaEventSynchronize(e));
    float one;
    CK(cudaEventElapsedTime(&one, s, e));
    int iters = (int)fmax(3, fmin(50, 1500.0 / fmax(one, 1e-3)));  // aim for ~1.5 s per kernel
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
    int N = argc > 1 ? atoi(argv[1]) : 4096;
    size_t bytes = (size_t)N * N * sizeof(float);
    std::vector<float> hA(N * (size_t)N), hB(N * (size_t)N), hC(N * (size_t)N), hRef(N * (size_t)N);
    srand(0);
    for (auto& x : hA) x = (float)rand() / RAND_MAX * 2.f - 1.f;
    for (auto& x : hB) x = (float)rand() / RAND_MAX * 2.f - 1.f;

    float *A, *B, *C;
    CK(cudaMalloc(&A, bytes));
    CK(cudaMalloc(&B, bytes));
    CK(cudaMalloc(&C, bytes));
    CK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));

    double flops = 2.0 * N * N * (double)N;
    cublasHandle_t h;
    cublasCreate(&h);
    // Plain FP32 (no TF32) so cuBLAS does exactly what our kernels do.
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    const float one = 1.f, zero = 0.f;
    // cuBLAS is column-major: row-major C = A @ B is column-major C^T = B^T @ A^T.
    auto cublas = [&] { cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, B, N, A, N, &zero, C, N); };
    float ms = time_ms(cublas, flops);
    CK(cudaMemcpy(hRef.data(), C, bytes, cudaMemcpyDeviceToHost));
    // Independent check of cuBLAS itself: 256 random entries against an FP64 CPU dot product.
    double worst = 0, scale = 0;
    for (int s = 0; s < 256; ++s) {
        int i = rand() % N, j = rand() % N;
        double acc = 0;
        for (int k = 0; k < N; ++k) acc += (double)hA[(size_t)i * N + k] * hB[(size_t)k * N + j];
        worst = fmax(worst, fabs(acc - hRef[(size_t)i * N + j]));
        scale = fmax(scale, fabs(acc));
    }
    printf("CHECK cuBLAS vs FP64 CPU (256 entries): max rel err %.2e\n", worst / scale);
    printf("RESULT cuBLAS %.3f %.1f 0\n", ms, flops / ms / 1e6);

    auto check = [&](const char* name, auto launch) {
        CK(cudaMemset(C, 0, bytes));
        float t = time_ms(launch, flops);
        CK(cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost));
        printf("RESULT %s %.3f %.1f %.2e\n", name, t, flops / t / 1e6, max_rel_err(hC, hRef));
        fflush(stdout);
    };

    dim3 b32(32, 32);
    dim3 g32(N / 32, N / 32);
    check("1_naive", [&] { k1_naive<<<g32, b32>>>(N, A, B, C); });
    check("2_coalesced", [&] { k2_coalesced<<<g32, b32>>>(N, A, B, C); });
    check("3_smem_tiling", [&] { k3_smem<<<g32, b32>>>(N, A, B, C); });
    check("4_blocktile_1d", [&] {
        k4_blocktile1d<64, 64, 8, 8><<<dim3(N / 64, N / 64), 64 * 64 / 8>>>(N, A, B, C); });
    check("5_blocktile_2d", [&] {
        k5_blocktile2d<128, 128, 8, 8, 8><<<dim3(N / 128, N / 128), 256>>>(N, A, B, C); });
    check("6_vectorized", [&] {
        k6_vectorized<128, 128, 8, 8, 8><<<dim3(N / 128, N / 128), 256>>>(N, A, B, C); });

    cublasDestroy(h);
    cudaFree(A); cudaFree(B); cudaFree(C);
    return 0;
}
