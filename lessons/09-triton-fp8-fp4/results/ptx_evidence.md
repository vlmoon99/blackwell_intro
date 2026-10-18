# What the compiler emitted (from each kernel's PTX)

## BF16
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
global loads used: cp.async.cg.shared.global

## FP8 per-tensor
mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
global loads used: cp.async.cg.shared.global, ld.global.b32

## FP8 per-row/col
mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
global loads used: cp.async.cg.shared.global, ld.global.b32

## MXFP8
mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0
global loads used: cp.async.ca.shared.global, cp.async.cg.shared.global

## MXFP4
mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0
global loads used: cp.async.ca.shared.global

## NVFP4, no hints
mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
global loads used: cp.async.ca.shared.global, ld.global.b8

## NVFP4
mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
global loads used: cp.async.ca.shared.global
