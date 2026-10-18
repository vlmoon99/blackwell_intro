### Does nvcc accept this instruction family for this GPU?

| instruction family                    | sm_121a (GB10)   | sm_120a (RTX 50)   | sm_100a (B200)   | sm_90a (H100)   |
|---------------------------------------|------------------|--------------------|------------------|-----------------|
| mma.sync BF16 (warp, Ampere+)         | ✅                | ✅                  | ✅                | ✅               |
| mma.sync FP8 (warp, Ada+)             | ✅                | ✅                  | ✅                | ✅               |
| wgmma (warpgroup, Hopper)             | ❌                | ❌                  | ❌                | ✅               |
| tcgen05 / TMEM (Blackwell datacenter) | ❌                | ❌                  | ✅                | ❌               |

nvcc on sm_121a: `Instruction 'tcgen05.alloc' not supported on .target 'sm_121a'`
