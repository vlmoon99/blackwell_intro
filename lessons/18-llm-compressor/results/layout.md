### What is stored for `model.layers.0.mlp.down_proj.*` (BF16 original: weight BF16 [4096, 12288])

| tool | scheme | tensor | dtype | shape |
|---|---|---|---|---|
| llm-compressor | W4A16 GPTQ | `weight_packed` | I32 | [4096, 1536] |
| llm-compressor | W4A16 GPTQ | `weight_scale` | BF16 | [4096, 96] |
| llm-compressor | W4A16 GPTQ | `weight_shape` | I64 | [2] |
| llm-compressor | NVFP4 (W4A4) | `input_global_scale` | F32 | [1] |
| llm-compressor | NVFP4 (W4A4) | `weight_global_scale` | F32 | [1] |
| llm-compressor | NVFP4 (W4A4) | `weight_packed` | U8 | [4096, 6144] |
| llm-compressor | NVFP4 (W4A4) | `weight_scale` | F8_E4M3 | [4096, 768] |
| llm-compressor | FP8 dynamic | `weight` | F8_E4M3 | [4096, 12288] |
| llm-compressor | FP8 dynamic | `weight_scale` | BF16 | [4096, 1] |
| ModelOpt (lesson 17) | NVFP4 | `input_scale` | F32 | [] |
| ModelOpt (lesson 17) | NVFP4 | `weight` | U8 | [4096, 6144] |
| ModelOpt (lesson 17) | NVFP4 | `weight_scale` | F8_E4M3 | [4096, 768] |
| ModelOpt (lesson 17) | NVFP4 | `weight_scale_2` | F32 | [] |
| ModelOpt (lesson 17) | FP8 | `input_scale` | F32 | [] |
| ModelOpt (lesson 17) | FP8 | `weight` | F8_E4M3 | [4096, 12288] |
| ModelOpt (lesson 17) | FP8 | `weight_scale` | F32 | [] |
