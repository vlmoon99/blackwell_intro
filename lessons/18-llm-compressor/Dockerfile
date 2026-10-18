# Quantization image: the GB10 vLLM image + llm-compressor.
# llmcompressor 0.13.0 is the release whose pins fit this image (torch 2.11, transformers 5.12);
# it only bumps compressed-tensors 0.17 -> 0.18. vLLM itself is not used from this image.
FROM vllm-node:latest
RUN printf 'torch==2.11.0+cu130\ntransformers==5.12.1\n' > /tmp/pins.txt && \
    pip install --no-cache-dir --break-system-packages -c /tmp/pins.txt llmcompressor==0.13.0
ENTRYPOINT []
