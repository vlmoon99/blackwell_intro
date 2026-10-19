"""Measured GB10 (DGX Spark) numbers that later lessons use as bounds, in one place.

From the 2026-10-19 re-run. Re-measure with lessons 02, 04 and 16 and update here; every script that draws a
roofline or a bandwidth bound reads these instead of its own copy.
"""
READ_GBS = 260.8          # lesson 16: streaming read of a model's weights (the decode bound)
COPY_GBS = 245.0          # lesson 02: copy (read + write)
PEAK_BF16_MATMUL = 97.5   # lesson 02: best BF16 matmul in the M sweep, TFLOPS
TFLOPS_8K = {"BF16": 90.3, "FP8": 182.2, "NVFP4": 323.6}   # lesson 04: 8192^3 matmuls at ~90 W
