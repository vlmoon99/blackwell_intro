# 00 · Setup

**Goal:** a Python environment where PyTorch can see the Blackwell GPU and use its low-precision formats.

## Run it

```bash
# once: install uv (fast Python package manager) if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone git@github.com:vlmoon99/blackwell_intro.git
cd blackwell_intro
uv sync                                   # creates .venv with PyTorch for CUDA 13
uv run lessons/00-setup/check_env.py
```

## What you should see (DGX Spark)

```
PyTorch       : 2.14.1+cu130
GPU           : NVIDIA GB10
Compute cap.  : 12.1  (sm_121)
SMs           : 48
GPU memory    : 122 GiB (unified with the CPU on GB10)
Torch built for: ['sm_80', 'sm_90', 'sm_100', 'sm_110', 'sm_120']
  note: no native sm_121 build, running compatible sm_12x code
dtype torch.float4_e2m1fn_x2  : yes
nvcc          : Build cuda_13.4 ...
```

## What the words mean

- **Compute capability (sm_XY)**: the version number of the GPU's instruction set. Code compiled for one version only runs on compatible versions.
  - `sm_80` Ampere (A100)
  - `sm_90` Hopper (H100)
  - `sm_100` datacenter Blackwell (B200/GB200)
  - `sm_120` consumer and workstation Blackwell (RTX 5090, RTX PRO 6000)
  - `sm_121` **your GB10**, a close sibling of `sm_120`

  PyTorch ships `sm_120` code, and GB10 runs it fine.
- **`cu130`**: the PyTorch build made for CUDA 13.0. Blackwell needs CUDA 12.8 or newer, and GB10 works best on 13.x.
- **`float4_e2m1fn_x2`**: PyTorch's type for FP4 values, packed 2 per byte. Its presence means your PyTorch can feed FP4 data to the tensor cores. Lesson 04 uses it.

## Notes

- The pyproject pins the PyTorch index to `download.pytorch.org/whl/cu130`, so `uv sync` gets the CUDA build and not the CPU one.
- `uv` may print `~ nvidia-cusparselt-cu13` on every run. It's a harmless reinstall quirk. Add `-q` to hide it: `uv run -q ...`.
- Part 5 (CUDA C++) uses the system `nvcc` in `/usr/local/cuda` (13.4 on this machine). Part 7 (quantization tools) runs in separate Docker containers, because those tools pin their own PyTorch versions.
