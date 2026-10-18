### Seconds per metric per model (GB10, vLLM in a container)

| model        |   load s |   logprobs s |   GSM8K s |   MMLU s |   speed s |
|--------------|----------|--------------|-----------|----------|-----------|
| bf16         |    127.6 |         30.5 |     123.3 |     25.2 |     134.4 |
| bf16-repeat  |    112.5 |         31.1 |           |          |           |
| fp8-qwen     |     97.6 |         24.0 |      96.3 |     17.4 |      82.2 |
| nvfp4-nvidia |     66.1 |         24.5 |      54.0 |     12.9 |      48.2 |
