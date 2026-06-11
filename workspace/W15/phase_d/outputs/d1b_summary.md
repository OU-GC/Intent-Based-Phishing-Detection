# Phase D1b - LLM paraphrase perturbation


Paraphraser: `meta-llama/Llama-3.1-8B-Instruct` (base model, temperature=0.8). Applied to 300 phishing; 300 benign unchanged.

- Empty-rewrite fallbacks to original: 0
- Avg body length: 1456.5 -> 960.8 chars

Output: testset_paraphrase.parquet (600 rows).
