# 34 · Beyond LLMs: embeddings, image diffusion, speech (and video, on paper)

**Goal:** the Spark isn't only a chat box. Run one real workload from each other family (text embeddings for search, image generation, speech recognition) and put all of them on lesson 02's roofline next to LLM decoding. The point: the same GPU hits a *different* limit for each, and that decides what makes each one faster.

```bash
uv run -q lessons/34-beyond-llms/prepare_data.py   # once: SciFact + 73 LibriSpeech clips (~20 MB, models/beyond/)
bash lessons/34-beyond-llms/run.sh --smoke         # plumbing check, ~3 min
bash lessons/34-beyond-llms/run.sh                 # all workloads, ~4 min on an idle GB10 (measured) after ~9 GB of downloads
uv run -q lessons/34-beyond-llms/napkin.py         # roofline + video estimate only (CPU, final)
```

Everything runs in `bi-beyond`, the vLLM image plus `diffusers` and `soundfile` ([Dockerfile](Dockerfile)), so it shares the PyTorch build of lessons 17-30.

## 1. The roofline, all at once

[napkin.py](napkin.py) counts FLOPs and weight bytes per call. Intensity = FLOPs per byte of weights; the ridge point is 398 FLOP/byte (97.5 TFLOPS ÷ 245 GB/s, lessons 02 and 16). Results: [roofline.md](results/roofline.md).

![roofline](results/roofline.png)

| Workload | FLOP per byte | Limited by | Napkin time per call |
|---|---|---|---|
| LLM decode, 1 user (Qwen3-8B) | 1 | memory | 56.7 ms |
| LLM decode, 32 users | 32 | memory | 56.7 ms (same!) |
| LLM prefill, 512 tokens | 512 | compute | 73.0 ms |
| Embedding batch, 64 × 300 tokens (0.6B) | 19,200 | compute | 173 ms |
| Whisper encoder, 30 s of audio | 1,500 | compute | 19.7 ms |
| SDXL UNet step, 512 px | 310 | memory (just) | 21.0 ms |
| SDXL UNet step, 1024 px | 1,317 | compute | 69.4 ms |

- **Chat decoding is the odd one out.** It reads every weight to do 2 FLOPs per weight per user. Everything else processes hundreds or thousands of positions per weight read: tokens of a document, audio frames, latent pixels. Those are compute-bound, like training (lesson 28) and prefill.
- So the levers differ. For decode: fewer bytes (Part 7), batching (lesson 26), speculation (lesson 27). For the others: FLOPS. FP8/FP4 *maths* (not just storage), fewer steps, smaller inputs.
- SDXL at 512 px sits just under the ridge: a 2.6 B UNet on a 64 × 64 latent doesn't quite have enough work per weight. At 1024 px (4× the positions, 4.3× the FLOPs, since attention grows faster than pixels) it's firmly compute-bound. (This counts weights only; the UNet's convolution activations add memory traffic, so 512 px is even more memory-sensitive than shown.)

**Which numbers:** napkin.py uses 97.5 TFLOPS, lesson 02's peak, and 245 GB/s, lesson 16's first bandwidth measurement. With lesson 16's re-run (261 GB/s) the ridge moves to 374 FLOP/byte and the memory-bound floors get ~6% shorter (decode: 53.3 ms, as in lesson 16). SDXL at 512 px (310) stays on the memory side either way.

**Measured vs the roofline.** The napkin time is a floor: the slower of "all FLOPs at peak" and "all weight bytes at full bandwidth". Measured on an idle GPU:

| Workload | Napkin floor | Measured | Achieved | % of 97.5 TFLOPS |
|---|---|---|---|---|
| LLM decode, 1 user, BF16 linear layers (lesson 16) | 56.7 ms | 72.0 ms | 0.19 TFLOPS | 0.2% |
| Embedding, bge-m3, batch 64 | | | 40.6 TFLOPS | 42% |
| Embedding, Qwen3-Embedding-0.6B, batch 64 | | | 12.4 TFLOPS | 13% |
| SDXL UNet step, 512 px, batch 1 | 21.0 ms | 72.6 ms | 21.9 TFLOPS | 22% |
| SDXL UNet step, 512 px, batch 4 (per image) | | 46.0 ms | 34.6 TFLOPS | 35% |
| SDXL UNet step, 1024 px, batch 1 | 69.4 ms | 188 ms | 35.8 TFLOPS | 37% |

- **Decode sits on its roof**, at 79% of the bandwidth floor and doing almost no maths: the GPU waits for memory.
- **The compute-bound workloads use 60-200× more of the tensor cores than decode**, but none reaches its roof. They land at 13-42% of peak, because real networks aren't one big matmul: convolutions, normalizations, attention with odd shapes, many small kernels (likely; this lesson doesn't profile them; lesson 13's Nsight Compute would).
- **More work per call → closer to the roof**, exactly as the roofline predicts: the same UNet goes from 22% (512 px, batch 1) to 35% (batch 4) and 37% (1024 px).

## 2. Embeddings: search by meaning

[embeddings.py](embeddings.py): two open models embed 5,183 SciFact abstracts, then 300 test claims retrieve their supporting or refuting papers by cosine similarity.

| Model | How the vector is made |
|---|---|
| Qwen3-Embedding-0.6B | a Qwen3 decoder; vector = last token's hidden state; queries get an instruction prefix |
| BAAI/bge-m3 (568 M) | an XLM-RoBERTa encoder; vector = first ([CLS]) token's hidden state |

Measured ([results/embeddings.md](results/embeddings.md)), idle GPU, BF16, documents up to 512 tokens:

| Model | Docs/s (batch 64) | Tokens/s | ≈ TFLOPS | Query latency (batch 1) | nDCG@10 | Recall@100 |
|---|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | 44.6 | 14,119 | 12.4 | 10.3 ms | **0.702** | **0.957** |
| bge-m3 | **181.3** | **65,135** | **40.6** | **6.5 ms** | 0.657 | 0.904 |

(TFLOPS = 2 × non-embedding parameters × tokens ÷ time, attention not counted.)

### What you're seeing

1. **Quality vs speed, a real trade-off.** Qwen3-Embedding ranks better (nDCG@10 0.70 vs 0.66, and finds 96% vs 90% of the relevant abstracts in its top 100); bge-m3 embeds the corpus 4× faster. One benchmark of 300 queries, so the gap is indicative, not a general ranking.
2. **Embedding is compute work.** bge-m3 runs at 42% of peak, about 200× the share LLM decode gets. Every weight read is reused for ~19,000 tokens per batch (section 1).
3. **Why is Qwen3-Embedding 3× less efficient per FLOP?** Not proven here. Likely candidates: it is a decoder with a causal mask and left padding (attention kernels with padding masks often fall back to slower paths), and 28 thinner layers vs bge-m3's 24. A profile would tell.
4. **Latency vs throughput.** One query takes 6-10 ms; the whole 5,183-abstract corpus takes 29 s (bge-m3) to 116 s (Qwen3). That's why search systems embed documents offline in big batches and only queries online.

## 3. Image diffusion: SDXL-Turbo

[diffusion.py](diffusion.py): SDXL-Turbo (2.6 B UNet, distilled to 1-4 denoising steps; license: non-commercial research), BF16, guidance off. Each component is timed by wrapping its `forward`, and the UNet's FLOPs are counted with PyTorch's `FlopCounterMode`: **1.59 TFLOP per image per step at 512 px**.

Measured ([results/diffusion.md](results/diffusion.md)), idle GPU:

| Size | Steps | Batch | Images/s | Text encoders | UNet | VAE decode | UNet TFLOPS | Peak memory |
|---|---|---|---|---|---|---|---|---|
| 512 px | 1 | 1 | **5.16** | 7% | 38% | **50%** | 21.6 | 7.7 GB |
| 512 px | 4 | 1 | 2.44 | 3% | 71% | 23% | 21.9 | 7.7 GB |
| 512 px | 1 | 4 | 5.13 | 2% | 24% | **72%** | 34.6 | 9.2 GB |
| 1024 px | 1 | 1 | 1.60 | 2% | 30% | **65%** | 35.8 | 9.6 GB |

![sample](results/sdxl_turbo_512_4steps.png)

### What you're seeing

1. **At 1 step, the VAE decoder is the bottleneck.** It takes 50% of the time at 512 px and 65% at 1024 px; the 2.6 B UNet takes 38% and 30%. Distillation cut the UNet from ~50 calls to 1, but the decoder still runs once at full pixel resolution. That's why fast pipelines also shrink the VAE (e.g. "TAESD").
2. **Batching doesn't help here.** Batch 4 gives 5.13 images/s, the same as batch 1. The UNet gets more efficient (22 → 35 TFLOPS), but the VAE share grows to 72%, so the total doesn't move. Likely the decoder's convolutions at full resolution are already compute-heavy at batch 1, so batching gives them nothing.
3. **More steps cost UNet time almost linearly.** 4 steps take 0.41 s vs 0.19 s for 1: three more UNet calls of ~73 ms each.
4. **The UNet's efficiency follows the roofline** (section 1): 22% of peak at 512 px batch 1, near the ridge; 35-37% when there's more work per weight read.
5. **Memory is tiny for this box:** under 10 GB peak, so several such models fit next to an LLM.

## 4. Speech: Whisper large-v3-turbo

[speech.py](speech.py): 73 LibriSpeech dev-clean clips (English audiobooks), BF16. Whisper's encoder reads a 30 s log-mel spectrogram in one big pass; "turbo" keeps large-v3's 32-layer encoder but cuts the decoder from 32 layers to 4, because token-by-token decoding was the slow, memory-bound part.

Measured ([results/speech.md](results/speech.md), samples in [results/speech_samples.md](results/speech_samples.md)), 73 clips = 481 s of audio:

| Batch | Wall time | × real time | Encoder share | WER |
|---|---|---|---|---|
| 1 | 11.5 s | 42× | 53% | 4.4% |
| 16 | 5.2 s | **92×** | 73% | 4.4% |

### What you're seeing

1. **Batching helps the decoder, as predicted.** Batch 16 is 2.2× faster overall, and the encoder's share rises from 53% to 73%. The memory-bound part (the token-by-token decoder, like LLM decode) gained most; the compute-bound encoder was already efficient.
2. **Fast:** 8 minutes of speech transcribed in 5 seconds, 92× real time.
3. **The 4.4% WER is likely inflated by our scoring, not the model.** Whisper writes "Mr." where LibriSpeech's references spell "MISTER", and "Layton" for "LEIGHTON"; our normalizer only uppercases and strips punctuation, so every "Mr." counts as an error. Whisper's own English text normalizer maps these before scoring, and published LibriSpeech-clean WERs for large-v3 are around 2-3% (spec). Batch size didn't change a single word.

## 5. Video, on paper

Video diffusion models are diffusion transformers (DiT) over space *and* time. [napkin.py](napkin.py) estimates two published Wan2.1 configurations (81 frames, 50 steps, classifier-free guidance doubles each step) from their sizes alone. Not measured: [video_napkin.md](results/video_napkin.md).

| Model | Latent tokens | TFLOP per step | Attention share | Minutes at peak | at 60% of peak |
|---|---|---|---|---|---|
| Wan2.1 1.3B, 480p | 32,760 | 283 | 70% | 4.8 | 8.1 |
| Wan2.1 14B, 720p | 75,600 | 6,799 | 69% | 116 | 194 |

- **Attention dominates long videos**: every latent token attends to every other, so FLOPs grow with tokens² (→ 06.10). Doubling resolution quadruples tokens and multiplies attention by 16. That's why video models use sparse or windowed attention, fewer steps (distillation) and lower resolution plus upscaling.
- A 14B 720p clip at ~2-3 hours is a batch job on one Spark. Splitting the attention across two Sparks is one of Part 11's motivations.

## Go deeper

- **Quantizing these models:** FP8 / NVFP4 *maths* (not weight-only) is what helps compute-bound workloads; diffusers, TensorRT and ModelOpt support FP8 UNets and DiTs. Weight-only 4-bit, which helped decode so much, barely helps here.
- **Embeddings in production:** lesson 26's batching logic applies directly; vLLM can also serve embedding models behind an OpenAI-style `/v1/embeddings` endpoint.
- **Real video:** Wan2.x and LTX-Video run on a Spark through ComfyUI or diffusers; measure one and check the napkin.
