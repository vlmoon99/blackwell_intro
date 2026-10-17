"""Lesson 02: measure the two numbers that limit every GPU program,
memory bandwidth (GB/s) and compute (TFLOPS), and draw the roofline."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common.bench import save_table, time_cuda

HERE = pathlib.Path(__file__).parent
torch.manual_seed(0)

# ---------- 1. memory bandwidth ----------
print("1) Memory bandwidth: move 4 GiB around and time it")
n = 4 * 2**30 // 2  # 4 GiB of bf16
src = torch.ones(n, dtype=torch.bfloat16, device="cuda")
dst = torch.empty_like(src)
nbytes = src.numel() * src.element_size()

t_copy = time_cuda(lambda: dst.copy_(src), iters=10)        # reads 4 GiB + writes 4 GiB
t_read = time_cuda(lambda: src.sum(dtype=torch.float32), iters=10)  # reads 4 GiB
bw_rows = [
    {"test": "copy (read+write)", "GB/s": 2 * nbytes / t_copy / 1e9},
    {"test": "read only (sum)", "GB/s": nbytes / t_read / 1e9},
    {"test": "NVIDIA spec (LPDDR5x)", "GB/s": 273.0},
]
save_table(bw_rows, HERE / "results" / "bandwidth", "Memory bandwidth on GB10")
peak_bw = max(r["GB/s"] for r in bw_rows[:2]) * 1e9
del src, dst
torch.cuda.empty_cache()

# ---------- 2. matmul at different "arithmetic intensity" ----------
# y = x @ W with W (K x N) like one LLM layer. M = number of tokens processed together.
# FLOPs = 2*M*N*K ; bytes = 2*(M*K + K*N + M*N) for bf16.
# Small M (1 token = chatting with one user) -> almost all bytes are W -> memory bound.
print("\n2) BF16 matmul [M x 8192] @ [8192 x 8192], growing M (tokens processed at once)")
K = N = 8192
W = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
rows = []
for M in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]:
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    t = time_cuda(lambda: x @ W, iters=20)
    flops = 2 * M * N * K
    bytes_ = 2 * (M * K + K * N + M * N)
    rows.append({"M (tokens)": M, "intensity FLOP/byte": flops / bytes_,
                 "TFLOPS": flops / t / 1e12, "GB/s": bytes_ / t / 1e9, "time us": t * 1e6})
save_table(rows, HERE / "results" / "matmul_sweep", "BF16 matmul sweep")
peak_flops = max(r["TFLOPS"] for r in rows) * 1e12

ridge = peak_flops / peak_bw
print(f"\nPeak BW {peak_bw/1e9:.0f} GB/s, peak BF16 {peak_flops/1e12:.0f} TFLOPS")
print(f"Ridge point = {ridge:.0f} FLOP/byte: below it you wait for memory, above it you wait for math.")

# ---------- 3. plot ----------
xs = [2 ** (i / 4) for i in range(-8, 60)]
roof = [min(peak_flops, peak_bw * x) / 1e12 for x in xs]
fig, ax = plt.subplots(figsize=(8, 5))
ax.loglog(xs, roof, "k-", lw=2, label=f"roofline ({peak_bw/1e9:.0f} GB/s, {peak_flops/1e12:.0f} TFLOPS)")
ax.loglog([r["intensity FLOP/byte"] for r in rows], [r["TFLOPS"] for r in rows], "o-",
          color="#2a7ab9", label="measured BF16 matmul")
for r in rows:
    if r["M (tokens)"] in (1, 16, 256, 8192):
        ax.annotate(f"M={r['M (tokens)']}", (r["intensity FLOP/byte"], r["TFLOPS"]),
                    textcoords="offset points", xytext=(6, -12), fontsize=9)
ax.axvline(ridge, color="gray", ls="--", lw=1)
ax.text(ridge * 1.1, peak_flops / 1e12 / 30, f"ridge ~{ridge:.0f}", color="gray")
ax.text(1.2, peak_flops / 1e12 / 4, "memory-bound\n(LLM chat, 1 user)", fontsize=9)
ax.text(ridge * 4, peak_flops / 1e12 / 4, "compute-bound\n(training, prefill,\nbig batches)", fontsize=9)
ax.set_xlabel("arithmetic intensity (FLOP per byte moved)")
ax.set_ylabel("TFLOPS")
ax.set_title("GB10 roofline (BF16)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(HERE / "results" / "roofline.png", dpi=120)
print(f"saved {HERE / 'results' / 'roofline.png'}")
