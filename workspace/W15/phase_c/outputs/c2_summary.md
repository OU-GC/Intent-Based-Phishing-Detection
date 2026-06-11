# Phase C2 - teacher distillation summary

Teacher: `meta-llama/Llama-3.1-8B-Instruct` (BF16, vLLM offline batch). temperature=0.1, few-shot CoT, ground-truth label filter.

| Split | Total | Parse OK | Label match | Kept | Keep rate | Teacher acc |
|---|---:|---:|---:|---:|---:|---:|
| train | 4,200 | 4,053 | 3,659 | 3,659 | 87.1% | 90.3% |
| val | 200 | 193 | 176 | 176 | 88.0% | 91.2% |
