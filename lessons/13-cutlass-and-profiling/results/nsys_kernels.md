### 4. Nsight Systems: which GEMM kernels actually ran (4096³)

| launched by             | kernel name (as the GPU sees it)                                                                     |   calls |   avg µs |   TFLOPS at 4096³ |
|-------------------------|------------------------------------------------------------------------------------------------------|---------|----------|-------------------|
| PyTorch (cuBLAS) + ours | void gemm_fp4_kernel<(int)16, (int)3, (int)3>(const unsigned char *, const unsigned char *, const... |      10 |    726.5 |             189.2 |
| PyTorch (cuBLAS) + ours | cutlass3x_sm120_bstensorop_s16864gemm_block_scaled_ue4m3xe2m1_ue4m3xe2m1_f32_bf16_bf16_128x128x25... |      10 |    435.2 |             315.8 |
| CUTLASS example         | void cutlass::device_kernel<cutlass::gemm::kernel::GemmUniversal<cute::tuple<int, int, int, int>,... |      11 |    425.8 |             322.8 |
