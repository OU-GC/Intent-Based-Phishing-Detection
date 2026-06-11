# Intent-Based Phishing Detection with Hybrid Architecture and Robustness Evaluation

Term project for **LLM Applications in Cybersecurity** (NDHU CSIE, Spring 2026).

A proof-of-concept phishing email detector that combines a deterministic regex pre-filter
(Layer 1) with an LLM intent analyzer (Layer 2, Llama 3.1 8B Instruct), evaluated for
robustness against AI-generated adversarial inputs. The full write-up is in
[NDHU_611421220_歐冠新_Term_Project_Final.pdf](NDHU_611421220_歐冠新_Term_Project_Final.pdf);
planning documents (Traditional Chinese) are under [plan/](plan/).

## System architecture

```
Email (subject + sender + body + URLs)
  → Layer 1: deterministic pre-filter
      regex URL obfuscation / sender anomaly / social-engineering keyword features
  → Layer 2: LLM intent analyzer (Llama 3.1 8B, schema-enforced JSON output)
      zero-shot / few-shot CoT / LoRA fine-tuned
  → Layer 3: final classification + evidence for the analyst
      {label, intent: BEC | credential_theft | malware | benign, evidence[]}
```

## Key results

Four methods evaluated on a clean test set and four evasion test sets
(typo perturbation, URL obfuscation, LLM paraphrase, Bayesian poisoning). F1 scores:

| Method | clean | typo | urlobf | paraphrase | bayesian |
|---|---:|---:|---:|---:|---:|
| Zero-shot prompt | 0.858 | 0.916 | 0.894 | 0.819 | **0.431** |
| Few-shot CoT | 0.876 | 0.904 | 0.907 | 0.862 | **0.439** |
| LoRA fine-tuned | 0.998 | 1.000 | 0.998 | 0.998 | 1.000 |
| LoRA + Hybrid Layer 1 (main) | 0.995 | 0.998 | 0.997 | 0.993 | 1.000 |

The headline finding: *Bayesian poisoning* — a real evasion technique found in 2005–2007
phishing that dilutes phishing tokens with literary text — collapses prompt-based methods
(F1 ≈ 0.43) while the fine-tuned and hybrid systems are unaffected. Full matrices are in
[workspace/W15/phase_d/outputs/](workspace/W15/phase_d/outputs/).

## Repository layout

```
plan/                          Project plan + weekly execution plans (zh-TW)
workspace/
  W14/
    phase_a/preprocess.py      Nazario mbox + SpamAssassin → unified parquet (6,197 emails)
    phase_c/                   Prompt iteration (v0 → v1) + representative samples
    phase_d/                   JSON parsing-rate evaluation (Ollama Q4_K_M prototype)
  W15/
    phase_a/                   vLLM BF16 smoke tests + structured-output validation
    phase_b/prefilter.py       Hybrid Layer 1: regex features + augmented input
    phase_c/                   Train/val/test split, SFT data distillation, LoRA training
    phase_d/                   Adversarial test sets (typo / URL-obf / paraphrase /
                               Bayesian poisoning) + 4×5 robustness evaluation matrix
NDHU_611421220_歐冠新_Term_Project_Final.pdf   Final report
```

Each `outputs/` directory keeps the small result artifacts (metric tables, summaries,
training logs). Large regenerable artifacts (parquet datasets, SFT JSONL, LoRA adapter
weights, checkpoints) are git-ignored — see [.gitignore](.gitignore).

## Reproducing

1. **Data**: download the [Nazario Phishing Corpus](https://monkey.org/~jose/phishing/)
   (`phishing2.mbox`, `phishing3.mbox`) and
   [SpamAssassin easy_ham](https://spamassassin.apache.org/old/publiccorpus/), then run
   `workspace/W14/phase_a/preprocess.py`.
2. **Layer 1 features**: `workspace/W15/phase_b/prefilter.py` (CPU only; pandas + pyarrow).
3. **LoRA fine-tuning**: `workspace/W15/phase_c/c1_split.py` → `c2_make_sft_data.py`
   (teacher distillation via vLLM) → `c3_train_lora.py` (PEFT, r=16, ~0.52% trainable
   params, RTX 4090 24 GB).
4. **Robustness evaluation**: `workspace/W15/phase_d/d1*_*.py` to build the four evasion
   test sets, then `d2_eval_matrix.py` for the full method × test-set matrix.

Environment used for W15: Linux + RTX 4090, `vllm==0.7.3`, `torch==2.5.1`,
`transformers<4.49`, `peft`, `pandas`, `pyarrow`. The W14 prototype ran on Ollama
(Q4_K_M GGUF) on an RTX 4070 Laptop GPU.

## Notes & limitations

- Source corpora are from 2004–2007; the adversarial test sets (LLM paraphrase etc.)
  are used to close the gap to AI-era phishing. See the limitation sections in the report.
- Dataset files are not redistributed here; both corpora are publicly available at the
  links above.

## License

Code is released under the [MIT License](LICENSE). The final report PDF is © the author;
the Nazario and SpamAssassin corpora retain their original terms.
