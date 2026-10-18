### Our engine vs Hugging Face transformers (BF16, Qwen3-8B)

| prompt                                                      | tokens   |   max |logit diff| |   mean |logit diff| | top-1 agree   | KL max (nats)   | greedy 32 tokens identical to HF   |
|-------------------------------------------------------------|----------|--------------------|---------------------|---------------|-----------------|------------------------------------|
| The capital of France is                                    | 5        |              0.375 |               0.054 | 100%          | 1.43e-03        | 32/32                              |
| def fibonacci(n):\n                                         | 5        |              0.219 |               0.031 | 100%          | 4.50e-04        | 32/32                              |
| In one sentence, what does a GPU tensor                     | 12       |              0.000 |               0.000 | 100%          | 0.00e+00        | 32/32                              |
| decode mode: nocache (teacher-forced, 32 steps x 3 prompts) |          |              0.625 |                     | 99%           |                 | vs one full forward                |
| decode mode: cache (teacher-forced, 32 steps x 3 prompts)   |          |              0.969 |                     | 98%           |                 | vs one full forward                |
| decode mode: graph (teacher-forced, 32 steps x 3 prompts)   |          |              0.906 |                     | 99%           |                 | vs one full forward                |
