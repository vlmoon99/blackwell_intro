### Seconds per metric per model (GB10, vLLM in a container)

| model           |   load s |   logprobs s |   GSM8K s |   MMLU s |   speed s |
|-----------------|----------|--------------|-----------|----------|-----------|
| bf16            |    127.6 |         30.5 |     123.3 |     25.2 |     134.4 |
| llmc-nvfp4      |    126.7 |         24.1 |      81.7 |     12.5 |      50.3 |
| own-imatrix     |    130.6 |         27.5 |      74.6 |     16.8 |      50.2 |
| own-mixed       |    112.5 |         26.9 |      80.5 |     16.9 |      53.1 |
| llmc-nvfp4a16   |     79.7 |         41.1 |     107.5 |     35.0 |      51.3 |
| own-imatrix-a16 |     78.8 |         41.4 |     368.2 |     35.5 |      51.8 |
