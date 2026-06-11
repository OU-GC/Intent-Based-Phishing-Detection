# Phase D — Parsing Rate Evaluation

**N = 20 samples** (stratified: 10 phishing + 10 benign), seed = 43, model = `llama3.1:8b`, num_ctx = 4096, temperature = 0.1.

Condition A: prompt-only (no schema enforcement).  
Condition B: prompt + Ollama `format=<JSON schema>` (llama.cpp GBNF constrained sampling).

| Metric | A: prompt-only | B: schema-enforced |
|---|---|---|
| JSON parse OK            | 20/20 = 100.0%  | 20/20 = 100.0%  |
| Full schema OK           | 20/20 = 100.0% | 20/20 = 100.0% |
| Conditional rule OK      | 20/20 = 100.0% | 20/20 = 100.0% |
| Label accuracy*          | 18/20 = 90.0% | 18/20 = 90.0% |

*Label accuracy computed among schema-OK rows only (rows that produced a parseable label).