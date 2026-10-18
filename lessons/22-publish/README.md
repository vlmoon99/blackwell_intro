# 22 · (optional) Publish your checkpoint to Hugging Face

**Goal:** turn the lesson 20 checkpoint into something other people can use and trust: a Hub repository with the weights, a **model card** that says exactly how it was made, and the measured numbers next to the alternatives. Optional, and nothing here uploads anything unless you ask it to.

```bash
uv run -q lessons/22-publish/make_card.py own-mixed               # writes models/qwen3-8b-own-mixed/README.md
bash lessons/22-publish/upload.sh own-mixed <your-hf-user>        # dry run: shows the repo name, files, commands
hf auth login                                                     # once, with a *write* token
bash lessons/22-publish/upload.sh own-mixed <your-hf-user> --yes  # publishes (public)
```

## 1. What a quantized checkpoint folder contains

```
models/qwen3-8b-own-mixed/
  config.json              the model config + "quantization_config" (format, schemes, which layers)
  model.safetensors        packed FP4 / FP8 weights, scales, global scales (lesson 18 section 3)
  recipe.yaml              the llm-compressor recipe that produced it
  tokenizer.json, tokenizer_config.json, chat_template.jinja, generation_config.json
  README.md                the model card (written by make_card.py)
```

`config.json`'s `quantization_config` is what makes it *loadable*: vLLM reads `quant_method: compressed-tensors` and the per-group schemes, and picks a kernel per layer (lesson 18). The recipe is what makes it *reproducible*.

## 2. The model card

The card is the README of the Hub repo. The YAML header at the top is machine-readable and drives the Hub's search and widgets:

| Field | Ours | Why |
|---|---|---|
| `license` | `apache-2.0` | Qwen3-8B is Apache-2.0; a derivative keeps the base license |
| `base_model` + `base_model_relation: quantized` | `Qwen/Qwen3-8B` | the Hub links it under the original's "Quantizations" |
| `library_name` | `vllm` | how to run it |
| `tags` | `nvfp4`, `compressed-tensors`, `blackwell`, … | how people find it |

The body answers what a user needs before downloading 6 GB:
1. **The recipe**, precisely: which layers are in which format, how scales were chosen, what calibration data. Most published quants skip this (PLAN.md, "About recipes"). We have it, so we say it.
2. **Measured quality vs the alternatives**, on the same harness: KL vs BF16, perplexity, tasks with confidence intervals, and the paired difference vs BF16 (lesson 19). Comparing against other people's checkpoints, not just BF16, is what makes the numbers useful.
3. **Speed**, at 1 and 32 users, with the hardware named.
4. **Limits**: what wasn't tested.

`make_card.py` fills all of this from `lessons/20-own-recipe/results/` and `lessons/21-shootout/results/eval/raw/`, so the card can't drift from the measurements.

### Our card

[results/example_card_own-mixed.md](results/example_card_own-mixed.md) is the card `make_card.py` wrote for lesson 20's `own-mixed`. Note what it includes: ModelOpt's AWQ checkpoint scores better on MMLU than ours, and EXL3 beats everything at 4 bits for a single user (lesson 21). Both rows stay in the table, with one line on when to pick which. A card that only compares against weaker options is an advert; the comparison is what makes the numbers worth trusting.

## 3. Naming and versions

- Name it after the base model and the format: `Qwen3-8B-NVFP4-FP8-mixed`. People search by base model name.
- Say which tool versions made it (llm-compressor 0.13.0, compressed-tensors 0.18). Formats evolve: lesson 17's AWQ export already shows an engine refusing a checkpoint its own tool wrote.
- A Hub repo is a git repo: a better recipe later goes in as a new commit, and the old one stays reachable by revision.

## 4. Before you press `--yes`

- Read the generated card once. It is the only documentation most users will read.
- A public repo is public immediately. Use `hf repo create … --private` first if you want to look at it on the Hub before sharing.
- Weights never go into this course's git repo (`models/` is gitignored), only into the Hub.

## Go deeper

- **Collections:** group your quants of one model in a Hub collection, the way NVIDIA and RedHat do.
- **Eval results in the metadata:** the card header can carry `model-index` entries so the Hub shows your scores on the model page.
- **GGUF and EXL3:** other engines need other files (llama.cpp → GGUF, exllamav3 → EXL3, lesson 21). One base model usually ends up with a repo per format.
