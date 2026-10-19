# One place for GB10's measured numbers

**Extends:** lessons 19, 23, 24, 25, 26 (and the re-run of lessons 02, 04, 16).

Later lessons compare their speeds with bounds built from earlier measurements: the read bandwidth (lesson 16) and the matmul peaks (lessons 02 and 04). Each script used to carry its own copy of those numbers, so when lessons 02-17 were re-run on 2026-10-19 (bandwidth 245 → 261 GB/s, NVFP4 296 → 324 TFLOPS), five scripts and their tables kept the old values and the READMEs needed "against the re-run…" footnotes.

Now [`common/gb10.py`](../common/gb10.py) holds them:

```python
READ_GBS = 260.8          # lesson 16
COPY_GBS = 245.0          # lesson 02
PEAK_BF16_MATMUL = 97.5   # lesson 02
TFLOPS_8K = {"BF16": 90.3, "FP8": 182.2, "NVFP4": 323.6}   # lesson 04
```

and `lessons/19-eval-harness/eval.py`, `23-inference-from-scratch/run.py`, `24-attention-kernels/run.py`, `25-serving-engines/report.py` and `26-batching-throughput/napkin.py` import it. Rebuilt from saved measurements (no GPU): lesson 19 (`eval.py --compare-only`), 25 (`report.py`), 26 (`napkin.py`, `run.py --report`). Lessons 23 and 24 compute their bounds while measuring, so they need a GPU re-run.

What changed in the conclusions: single-user decode is 73-81% of the bandwidth bound (was quoted as 78-87%), engines in lesson 25 sit at ~80% (was ~85%), and lesson 26's measured speeds are 72-87% of its napkin model. None of the rankings or explanations changed: everything is ~6% further from its bound than the first numbers suggested.

**The habit:** measured hardware numbers are inputs, like a config. Keep them in one file, cite which lesson measured them, and re-derive every bound from it.
