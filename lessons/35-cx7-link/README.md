# 35 · The CX7 link: how fast can two Sparks talk?

**Goal:** before splitting any work across two Sparks, measure the wire between them: raw bandwidth and latency of the 200 GbE ConnectX-7 link, then what NCCL (the library every multi-GPU framework uses) actually gets out of it. Then compare with the memory bandwidth inside one Spark, because that ratio decides everything in lessons 36-38.

```bash
bash lessons/35-cx7-link/link_bench.sh     # raw link: RDMA bandwidth/latency vs size, both rails, TCP (~4 min, no GPU)
bash lessons/35-cx7-link/nccl.sh           # NCCL between the GPUs: all_reduce, all_gather, send/recv (~10 min)
```

Setup this lesson assumes (done once, needs root, outside this course): a QSFP cable between the two Sparks' ConnectX-7 ports, each half of the port on its own subnet with MTU 9000: **rail A** `192.168.177.1 ↔ .2` (RDMA device `rocep1s0f1`), **rail B** `192.168.178.1 ↔ .2` (`roceP2p1s0f1`). Everything here then runs as a normal user.

## 1. The link on paper

| | Spark ↔ Spark link | Inside one Spark (lesson 16) |
|---|---|---|
| Rated speed | 200 Gb/s per port (QSFP) | |
| In bytes | **25 GB/s** (÷ 8) | **261 GB/s** measured read bandwidth |
| How it's wired | the port is fed by **two PCIe Gen5 x4** links, one per "rail" | LPDDR5x on the same package |
| Per rail | x4 Gen5 ≈ 16 GB/s raw ≈ ~100-110 Gb/s usable | |

Two things to keep in mind from the start: the link is **~10× slower than the GPU's own memory**, and a single connection only uses half of it, because each rail is its own x4 PCIe link to its own network device. Software has to spread traffic over both rails to see 200 Gb/s.

## 2. The raw link (no GPU)

[link_bench.sh](link_bench.sh) uses `perftest` (`ib_write_bw`, `ib_write_lat`, `ib_read_lat`): RDMA writes straight into the other machine's memory, no kernel, no copies. Full table: [link_sizes.md](results/link_sizes.md).

![link](results/link.png)

| Path | Bandwidth | Small-message latency |
|---|---|---|
| RDMA write, one rail | **107.5 Gb/s = 13.4 GB/s** (from 16 KiB messages) | **1.9 µs** one way |
| RDMA write, both rails at once | **193.6 Gb/s = 24.2 GB/s** (96.8 + 96.8) | |
| RDMA read (a round trip by design) | | 3.5 µs |
| TCP, one stream, Python sockets | 16.3 Gb/s = 2.0 GB/s | |
| `ping` (kernel ICMP) | | 470 µs one way (0.93 ms round trip) |

### What you're seeing

1. **One rail tops out at ~105 Gb/s; you need both for the rated 200.** The sum of the two rails at once is 194 Gb/s, 97% of the port. That's the two PCIe x4 halves showing through.
2. **Bandwidth needs big messages.** At 1 KiB a write moves 61-68 Gb/s, at 128 B under 10. Below ~8 KiB, each message's fixed cost dominates; from 16 KiB the link is full. Collectives in lessons 36-37 send small messages (one token's activations: 8 KiB for Qwen3-8B), so latency, not bandwidth, will decide them.
3. **RDMA latency is ~2 µs; the kernel's network stack costs 250× more.** `ping` goes through the kernel's ICMP path and interrupt handling: ~0.5 ms each way. And plain TCP from Python moves only 16 Gb/s, an eighth of RDMA, because every byte is copied by the CPU through the socket stack. This is why NCCL uses RDMA (RoCE) when it can, and why its socket fallback is a last resort (section 3).
4. **Latency grows with size at exactly the link speed:** 1 MiB takes 84 µs = 1 MiB ÷ 12.5 GB/s. Above ~64 KiB, time ≈ bytes ÷ bandwidth; below, time ≈ 2 µs + a little.

## 3. NCCL between the two GPUs

[nccl.sh](nccl.sh) starts one rank on each Spark (vLLM image, host network, `/dev/infiniband` passed in, `--ulimit memlock=-1`, no root needed) and [nccl_bench.py](nccl_bench.py) times `all_reduce`, `all_gather` and `send/recv` from 8 B to 1 GiB, over three transports: RDMA on both rails, RDMA on one rail, and TCP sockets. NCCL's **bus bandwidth** is the number to compare with the link: for 2 GPUs an `all_reduce` of N bytes sends N bytes each way, so busbw = N ÷ time.

![nccl](results/nccl.png)

Summary: [nccl_summary.md](results/nccl_summary.md) · all_reduce at every size: [nccl_allreduce.md](results/nccl_allreduce.md).

| Transport | all_reduce, 8 B | all_reduce, 8 KiB | all_reduce busbw, 8 MiB | Peak busbw |
|---|---|---|---|---|
| **NCCL over RDMA, both rails** | **17 µs** | **25 µs** | 18.1 GB/s | **22.8 GB/s** (all_reduce, 512 MiB) · 23.5 send/recv |
| NCCL over RDMA, one rail | 27 µs | | 11.1 GB/s | 13.6 GB/s (all_reduce) |
| NCCL over TCP sockets | 205 µs | 212 µs | 1.5 GB/s | 2.0 GB/s |

NCCL's log confirms the path: `NET/IB : Using [0]rocep1s0f1/RoCE [1]roceP2p1s0f1/RoCE`, channels alternating between `NET/IB/0` and `NET/IB/1` (both rails), and `GDR 0`.

### What you're seeing

1. **NCCL gets 94% of the raw link, and needs both rails for it.** With one RDMA device listed, all_reduce peaks at 13.6 GB/s, one rail's worth (section 2). With both, a big all_reduce reaches 22.8 GB/s of bus bandwidth, against 24.2 GB/s for raw RDMA on both rails (section 2). Big transfers between the two GPUs run at about **1/11 of one GPU's memory bandwidth** (261 GB/s).
2. **A small collective costs ~15-25 µs, ten times the raw 2 µs.** NCCL launches a GPU kernel, hands the data to a proxy thread, and the proxy posts the RDMA operation and waits for the other side. That fixed cost is what tensor parallelism pays twice per layer per token (lesson 36): 72 all-reduces of 8 KiB for Qwen3-8B ≈ 72 × 25 µs ≈ 1.8 ms per token.
3. **Bandwidth arrives late.** Under 128 KiB an all_reduce is latency, not bandwidth (0.3 GB/s at 8 KiB). It takes ~8 MiB messages to get 18 GB/s. Inference collectives are small, training's gradient all-reduces are big (lesson 37): two very different regimes on the same wire.
4. **TCP is 10× worse on both counts:** 205 µs and 2 GB/s for all_reduce. If a misconfigured container can't see `/dev/infiniband`, NCCL silently falls back to sockets and everything distributed gets 10× slower. Check the log for `NET/IB` before trusting any multi-node number.
5. **`GDR 0`: no GPUDirect RDMA**, so the NIC reads and writes a host-side staging buffer. On GB10 that buffer sits in the same LPDDR5x as the GPU's tensors, so staging costs a memory copy, not a trip across PCIe. Even so, NCCL still reaches 94% of the wire.
6. **Some sizes are slower than the next bigger one** (512 KiB all_reduce: 403 µs, 2 MiB: 302 µs). Around there NCCL switches protocols (LL → LL128 → Simple) and channel counts, and our timings use only 20 repetitions above 1 MiB; treat single points as ±20%.
7. **Small send/recv times are not one-way latencies.** For a send of a few bytes, rank 0's timer stops once the data is handed off to NCCL's proxy, so the TCP and RDMA rows look alike there. The all_reduce rows, which must wait for the other GPU's data, are the honest latency numbers.

### When NCCL can't register memory

Several runs in this part failed at startup with
```
NCCL WARN Call to ibv_reg_mr_iova2 failed with error Cannot allocate memory
transport/net_ib/reg.cc:80 (ncclIbRegMrDmaBufInternal) -> 2
```
on Spark-1 only, while plain RDMA (`ib_write_bw`) on the same device kept working and plenty of memory was free. Our first guesses (slow release of the previous process's registrations; we added `NCCL_DMABUF_ENABLE=0` and pauses between jobs) only made it rarer.

**The cause is a kernel boot setting** (it matches the reports linked below, and the fix below made every failing run in lessons 36-37 start on the first try). Both Sparks run kernel `7.0.0-1019-nvidia`. On this kernel, memory reserved at boot for KHO (kexec handover) is released afterwards as *CMA* pageblocks, and pages in those blocks can't be long-term pinned, which is exactly what the NIC needs to register a buffer. Whenever NCCL's buffers happen to land there, registration fails with ENOMEM. Hence "intermittent". The tell-tale sign is in `/proc/meminfo`:

```
Spark-1:  CmaTotal: 0 kB   CmaFree: 843852 kB     <- CMA pages that "don't exist" but are free
Spark-2:  CmaTotal: 0 kB   CmaFree:      0 kB
```

The fix is the boot parameter `kho=off`. NVIDIA ships it as a package, `nvidia-spark-grub-kho` (one file, `/etc/default/grub.d/nvidia-spark-kho.cfg`). Spark-2 had it installed, Spark-1 didn't: the one boot difference we found between the two machines. To fix a Spark:

```bash
sudo apt install nvidia-spark-grub-kho    # adds kho=off to GRUB_CMDLINE_LINUX_DEFAULT
sudo update-grub && sudo reboot
grep kho /proc/cmdline; grep Cma /proc/meminfo   # after reboot: kho=off present, CmaFree 0
```

After the fix, Spark-1 shows `CmaFree: 0 kB` too.

The community found the same ([NVIDIA forum thread on 7.0.0-1019](https://forums.developer.nvidia.com/t/dgx-spark-regression-kernel-7-0-0-1019-nvidia-causes-nccl-roce-ibv-reg-mr-iova2-enomem-6-17-0-1032-works/383023?page=2), [KHO/CMA analysis](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark/issues/259)). The general lesson: when one of two "identical" machines fails, diff them (`uname -r`, `/proc/cmdline`, installed packages) before tuning the software. `NCCL_DMABUF_ENABLE=0` costs ~20% at 8 MiB messages (14.6 vs 18.1 GB/s, [ib2-nodmabuf.json](results/raw/ib2-nodmabuf.json)) and isn't needed once `kho=off` is set.

## Go deeper

- **What the rails mean for NCCL:** `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1` lists both RDMA devices, and NCCL stripes channels over them. With one listed, expect one rail's ~13 GB/s at best.
- **GPUDirect RDMA on a unified-memory machine:** on a discrete GPU, GPUDirect lets the NIC read GPU memory without staging it in host RAM. On GB10, CPU and GPU share the same LPDDR5x, so "host" and "device" buffers are the same physical memory; the NCCL log (`results/raw/*.rank0.log`) says which path it chose.
- **Hot-plug gotcha:** after re-plugging the QSFP cable, the link can come back at ~13 Gb/s per rail. A full power cycle (unplug power for a minute) fixes it; a reboot may not. Re-run `link_bench.sh` before trusting any number in lessons 36-38.
