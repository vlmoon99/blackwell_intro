# Fine-tuning image for lessons 29-30: the GB10 vLLM image + peft, bitsandbytes and datasets.
# The base image's torch and transformers are kept (pip constraint), so training and serving share one build.
ARG BASE=vllm-node:latest
FROM ${BASE}
RUN pip freeze | grep -iE "^(torch|transformers|triton)==" > /tmp/keep.txt && \
    pip install --no-cache-dir --break-system-packages -c /tmp/keep.txt peft bitsandbytes datasets matplotlib tabulate && \
    python3 -c "import peft, bitsandbytes, torch; print('peft', peft.__version__, 'bnb', bitsandbytes.__version__, 'torch', torch.__version__)"
ENTRYPOINT []
