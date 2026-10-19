### Seconds per metric per model (GB10, vLLM in a container)

| model                   |   load s |   logprobs s |   GSM8K s |   MMLU s |   speed s |
|-------------------------|----------|--------------|-----------|----------|-----------|
| bf16                    |    127.6 |         30.5 |     123.3 |     25.2 |     134.4 |
| llmc-nvfp4              |    126.7 |         24.1 |      81.7 |     12.5 |      50.3 |
| l32-qat-nvfp4           |    133.9 |         24.8 |      68.5 |     12.8 |      50.8 |
| l32-distill-nvfp4       |    133.1 |         24.8 |      84.4 |     12.7 |      50.8 |
| l32-qat-merged-bf16     |    133.5 |         30.6 |           |     25.0 |           |
| l32-distill-merged-bf16 |    135.0 |         30.5 |           |     25.0 |           |
