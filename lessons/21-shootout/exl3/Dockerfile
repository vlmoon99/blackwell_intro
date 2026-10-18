# exllamav3 (EXL3 format) on top of the GB10 vLLM image, compiled for sm_121.
# EXL3 is a different engine from vLLM: its own kernels, its own file format (trellis-coded quantization, QTIP-style).
ARG BASE=vllm-node:latest
FROM ${BASE}
ARG EXL3_REF=master
ENV TORCH_CUDA_ARCH_LIST="12.1" MAX_JOBS=16
RUN pip freeze | grep -iE "^(torch|transformers)==" > /tmp/keep.txt && \
    pip install --no-cache-dir --break-system-packages -c /tmp/keep.txt ninja && \
    pip install --no-cache-dir --break-system-packages --no-build-isolation -c /tmp/keep.txt \
        "git+https://github.com/turboderp-org/exllamav3@${EXL3_REF}" && \
    python3 -c "import importlib.metadata as m, exllamav3; print('exllamav3', m.version('exllamav3'))"
ENTRYPOINT []
