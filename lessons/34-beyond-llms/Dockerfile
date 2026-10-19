# Lesson 34: the GB10 vLLM image + diffusers (image generation) and soundfile (audio), keeping its PyTorch.
ARG BASE=vllm-node:latest
FROM ${BASE}
RUN pip freeze | grep -iE "^(torch|transformers|triton)==" > /tmp/keep.txt && \
    pip install --no-cache-dir --break-system-packages -c /tmp/keep.txt diffusers accelerate soundfile matplotlib tabulate && \
    python3 -c "import diffusers, soundfile, torch; print('diffusers', diffusers.__version__, 'torch', torch.__version__)"
ENTRYPOINT []
