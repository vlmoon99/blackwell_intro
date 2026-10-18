### What tl.dot compiles to (128x128x64, 4 warps, 3 stages)

| PTX target   | PTX tensor-core instr                               | SASS HMMA count / kinds   |   LDSM (smem->reg) |   LDGSTS (async copy) |   registers |   spills |   shared mem (KB) |
|--------------|-----------------------------------------------------|---------------------------|--------------------|-----------------------|-------------|----------|-------------------|
| sm_121a      | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 | 128 / HMMA.16816.F32.BF16 |                 32 |                    48 |         255 |        0 |              64.0 |
