# ModelOpt on top of a vLLM image built for GB10 (sm_121), so quantize and serve share one PyTorch.
# Build:  docker build -t bi-modelopt:local --build-arg BASE=<your vllm image> lessons/17-modelopt
ARG BASE=vllm-node:latest
FROM ${BASE}
# Keep the base image's torch: only add ModelOpt and the calibration-data loader.
RUN pip freeze | grep -iE "^(torch|transformers)==" > /tmp/keep.txt && \
    pip install --no-cache-dir -c /tmp/keep.txt "nvidia-modelopt[hf]" datasets && \
    python3 -c "import modelopt, torch; print('modelopt', modelopt.__version__, 'torch', torch.__version__)"
