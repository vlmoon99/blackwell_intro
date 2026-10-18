# 14 · Why NVIDIA is so expensive

**Goal:** explain the price of NVIDIA hardware with numbers: what a chip costs to make, what it sells for, what a dollar buys, and what keeps competitors out. Performance numbers for GB10 are the ones measured in lessons 02-13; everything else is public data with a source in [market.json](market.json).

```bash
uv run -q lessons/14-why-nvidia-is-expensive/economics.py     # CPU only, takes a second
```

> Prices move fast, and several are estimates. Treat them as order-of-magnitude inputs, not quotes. Each one is dated in `market.json`.

## 1. The business

| Year | Revenue | Data center | Data center share | GAAP gross margin |
|---|---|---|---|---|
| to Jan 2025 | $130.5 B | $115.2 B | 88% | 75.0% |
| to Jan 2026 | $215.9 B | $193.7 B | 90% | 71.1% (Q4: 75.0%) |

Source: NVIDIA's results press releases ([FY2026](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000019/q4fy26pr.htm)). Nine dollars in ten come from data-center chips, and about three quarters of each dollar is gross profit. A normal hardware company makes 30-40%. That's a software company's margin on a hardware product.

## 2. Price vs cost to make

| Chip | Est. cost to make | Approx. price | Price / cost | Margin on the chip |
|---|---|---|---|---|
| H100 | ~$3,320 | ~$27,500 | 8.3× | 88% |
| B200 | ~$6,400 | ~$35,000 | 5.5× | 82% |

Costs: [Epoch AI's B200 estimate](https://epoch.ai/data-insights/b200-cost-breakdown) (range $5,700-7,300), and a widely reported Raymond James estimate for H100. They count only the parts and the manufacturing, with no R&D, software or sales. NVIDIA's whole-company margin (~71-75%) is lower because it pays for those.

Where the B200's $6,400 goes (Epoch AI):

```
HBM memory (8 stacks)        ~$2,900   ██████████████  ~45%
CoWoS packaging              ~$1,100   █████
packaging yield loss         ~$1,000   █████
logic dies (TSMC 4NP)          <15%    ███
other (substrate, test, …)       rest  ██
```

**The silicon you'd guess is expensive is the cheap part.** The two big dies we keep talking about are under 15% of the cost. Memory and packaging are two thirds. This is the same story as lesson 02 from the other side: bandwidth is what everybody is short of, so HBM is what everybody pays for.

## 3. What a dollar buys

![per dollar](results/per_dollar.png)

| Chip | Numbers | Price | $ per BF16 TFLOPS | $ per TFLOPS (best format) | $ per GB/s | $ per GB of memory |
|---|---|---|---|---|---|---|
| H100 SXM | spec | $27,500 | 27.8 | 13.9 (FP8) | 8.2 | 344 |
| B200 | spec | $35,000 | 15.6 | **3.9** (NVFP4) | **4.5** | 194 |
| DGX Spark (GB10) | measured | $4,699 | 51.1 | 14.2 (NVFP4) | 18.8 | **37** |

- **B200 is the cheapest compute and bandwidth per dollar**, even at $35k. The expensive chip is the efficient one: each new generation (lesson 05) delivers more per dollar, which is why customers keep paying.
- **The Spark is the cheapest memory per dollar** by 5-9×. That's what you're buying: 128 GB on a desk. Its price is the *whole computer* (CPU, SSD, 200 GbE NIC), while the other prices are a bare GPU that still needs a server around it (a complete 8-GPU HGX system costs several hundred thousand dollars).
- The Spark's MSRP went from $3,999 to $4,699 in February 2026 "because of worldwide constraints in memory supply", the same HBM/DRAM squeeze as in section 2.

## 4. Tokens per dollar

The 06.10 napkin model for Qwen3-30B-A3B (the MoE target of Part 7) at 4k context, owning the chip for 3 years at 100% use and $0.15/kWh, or renting it at the [Oct 2026 median on-demand price](https://uvik.net/blog/gpu-price-index/):

| Chip | Format | 1 user tok/s | Users that fit | All users tok/s | Own: $/h | Own: M tok per $ | Rent: $/h | Rent: M tok per $ | M tok per kWh |
|---|---|---|---|---|---|---|---|---|---|
| H100 SXM | FP8 | 893 | 103 | 4,794 | 1.15 | 15.0 | 4.20 | 4.1 | 24.7 |
| B200 | NVFP4 | 3,367 | 359 | 17,094 | 1.48 | **41.5** | 8.19 | 7.5 | **61.5** |
| DGX Spark (GB10) | NVFP4 | 109 | 242 | 528 | 0.20 | 9.5 | – | – | 13.6 |

These are upper bounds from bytes ÷ bandwidth, not benchmarks; lesson 25 measures real serving.

**What you're seeing:**

1. **With many users, every chip is limited by memory, not maths.** Each user's KV cache (0.4 GB at 4k context) is read in full for every token (→ 06.10), so throughput ≈ bandwidth ÷ KV bytes. The FP4 TFLOPS hardly matter here. They matter for prefill, training and big batches of short prompts.
2. **Owning a B200 makes tokens 4× cheaper than owning a Spark**, and 4.5× more per kWh. At scale, data-center chips win on cost per token.
3. **Renting erases most of that.** At the median cloud price, a B200 gives 7.5 M tokens per dollar, close to owning a Spark (9.5). The cloud's margin sits on top of NVIDIA's.
4. **A Spark wins where the big chips can't play:** one person, private data, no hourly bill, and 128 GB to hold models that don't fit in 80 GB.

## 5. The moats: why customers pay

| Moat | What it is | Where you met it in this course |
|---|---|---|
| **CUDA software** | 20 years of libraries: cuBLAS, cuDNN, CUTLASS, NCCL, TensorRT, plus every framework built on them | Lessons 10-13: our hand-written FP4 kernel reached 193 TFLOPS; cuBLAS/CUTLASS reached 330-355 |
| **Formats first** | FP8 (Hopper), then FP4 + block scaling (Blackwell), in hardware *and* software on day one | Lesson 04: each smaller format ≈ 2× throughput at the same power |
| **Networking** | NVLink (1.8 TB/s per GPU) and Mellanox InfiniBand/Ethernet. Training needs thousands of GPUs to act as one | The Spark's 200 GbE ConnectX-7 port (Part 11) is the same family |
| **Supply** | NVIDIA booked most of TSMC's CoWoS packaging and much of the world's HBM years ahead | Section 2: packaging and memory are two thirds of the cost |
| **Pace** | A new generation every ~1-2 years, each cheaper per TFLOPS (section 3) | Lesson 05: 29× more peak AI maths from A100 to B200 in four years |

The software moat is the hardest to copy. Matching a chip's TFLOPS on paper is the easy part; matching cuBLAS on every shape, every format, every new model the week it appears is what takes years.

## 6. The competition

- **AMD MI355X:** 288 GB HBM3E, ~8 TB/s, FP4/FP6 in hardware. On paper it's at or above B200 in memory, and it's usually sold for less. The gap is software (ROCm vs CUDA), and it's narrowing.
- **Google TPU (Ironwood):** competitive per chip, and Google trains its own models on it. You can only rent it in Google Cloud.
- **Custom ASICs** (AWS Trainium, Meta MTIA, Microsoft Maia, and others): the hyperscalers build their own to cut their NVIDIA bill. They are NVIDIA's biggest customers *and* its most serious long-term threat.

Competition so far has dented the margin (75% → 71% in FY2026) but not the market share.

## Go deeper

- **Epoch AI cost breakdown:** https://epoch.ai/data-insights/b200-cost-breakdown, with the ranges behind every number in section 2.
- **SemiAnalysis** writes the most detailed (often paywalled) analyses of NVIDIA's supply chain, CoWoS capacity and GPU rental prices.
- **Change the assumptions:** edit `market.json` (price, power, electricity, years) and re-run. At 30% utilisation instead of 100%, owning gets ~3× more expensive per token, and renting starts to win. That's the real calculation every buyer does.
- **Why HBM is expensive:** a stack is 8-12 DRAM dies drilled with thousands of through-silicon vias and stacked, and yields multiply per layer. Only three companies make it (SK hynix, Samsung, Micron).
