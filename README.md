# Intent-Based Phishing Detection with Hybrid Architecture and Robustness Evaluation

Term project for **LLM Applications in Cybersecurity** (NDHU CSIE, Spring 2026).

A proof-of-concept phishing email detector built as a **three-layer hybrid pipeline**: a
deterministic regex pre-filter (Layer 1) feeds an LLM intent analyzer (Layer 2, Llama 3.1 8B
Instruct), whose schema-valid JSON verdict is assembled into a final classification with
analyst-facing evidence (Layer 3). "Hybrid" refers to the regex + LLM combination across the
pipeline (the *Hybrid Necessity* idea); **Layer 1 is the only deterministic layer, hence the
name "Hybrid Layer 1"** - there is one pre-filter layer, not several. The system is evaluated
for robustness against AI-generated adversarial inputs.

## System architecture

```
Email (subject + sender + body + URLs)
  -> Layer 1: deterministic pre-filter
       regex URL obfuscation / sender anomaly / social-engineering keyword features
  -> Layer 2: LLM intent analyzer (Llama 3.1 8B, schema-enforced JSON output)
       zero-shot / few-shot CoT / LoRA fine-tuned
  -> Layer 3: final classification + evidence for the analyst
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

The headline finding: *Bayesian poisoning* - a real evasion technique found in 2005-2007
phishing that dilutes phishing tokens with literary text - collapses prompt-based methods
(F1 drops by ~0.43) while the fine-tuned and hybrid systems are unaffected. Robustness gap
(clean F1 minus perturbed F1) for the Bayesian column: zero-shot +0.426, few-shot +0.437,
LoRA -0.002, main -0.005.

Supporting numbers (full artifacts under each `outputs/` directory):

- **Dataset** ([data/outputs/table1.md](data/outputs/table1.md)): 6,197 emails - 3,697 phishing
  (Nazario) + 2,500 benign (SpamAssassin), incl. an 84-email BEC subset.
- **Distillation** ([training/outputs/distill_summary.md](training/outputs/distill_summary.md)):
  teacher accuracy ~90%, ground-truth keep rate ~87% -> 3,659 train / 176 val SFT examples.
- **LoRA fit** ([training/lora_out/train_summary.md](training/lora_out/train_summary.md)):
  r=16, alpha=32, 3 epochs, only 41.9M / 8.07B params trainable (0.52%); final eval loss 0.667.
- **Full matrices** ([evaluation/outputs/matrix_f1.md](evaluation/outputs/matrix_f1.md),
  [matrix_full.md](evaluation/outputs/matrix_full.md)): accuracy / precision / recall / F1 per cell.

## Repository layout

```
data/preprocess.py         Nazario mbox + SpamAssassin -> unified parquet (6,197 emails)
prompts/                   Prompt iteration (v0 -> v1) + representative samples
prefilter/prefilter.py     Hybrid Layer 1: regex features + augmented input
training/
  split_dataset.py         stratified train / val / test split
  distill_sft.py           teacher distillation -> SFT supervision data
  train_lora.py            LoRA fine-tuning (transformers Trainer + PEFT)
  draw_training_curve.py   plot train / eval loss
evaluation/
  perturb_cpu.py           typo + URL-obfuscation test sets (CPU, rule-based)
  perturb_paraphrase.py    LLM paraphrase test set (base-model rewrite)
  find_bayesian_poison.py  flag naturally Bayesian-poisoned phishing
  eval_matrix.py           4-method x 5-testset robustness matrix
experiments/               Exploratory work superseded by the main pipeline:
  ollama_prototype/        Early JSON parsing-rate evaluation (Ollama Q4_K_M)
  vllm_smoke_tests/        vLLM BF16 smoke tests + structured-output validation
```

Each `outputs/` directory keeps the small result artifacts (metric tables, summaries,
training logs). Large regenerable artifacts (parquet datasets, SFT JSONL, LoRA adapter
weights, checkpoints) are git-ignored - see [.gitignore](.gitignore).

## Training pipeline

The system is built and evaluated in four stages; arrows show data flow.

**1. Preprocess** (`data/preprocess.py`, CPU)
Parse the Nazario mbox (phishing) and SpamAssassin easy_ham (benign) corpora into one
`preprocessed.parquet` with columns `id, source, label, intent_hint, subject, sender,
body, urls, ...`. HTML bodies are flattened; a small BEC subset is tagged by subject.

**2. Hybrid Layer 1** (`prefilter/prefilter.py`, CPU)
For every email, derive deterministic regex/string signals (URL obfuscation, sender
anomaly, social-engineering keywords), a transparent `layer1_risk_score`, and a human-readable
`layer1_summary`. These are folded back into the email as `augmented_input` - the exact text
the **main** system feeds to Layer 2. Also emits a Layer-1-only risk-score baseline.

**3. Train the LoRA student** (`training/`, GPU)

```
split_dataset.py   stratified split: test 300+300 (held out), val 100+100,
                   train down-sampled to 2,100+2,100 (class-balanced)
   -> distill_sft.py   teacher = base Llama-3.1-8B (few-shot CoT, vLLM offline batch);
                       reason then emit {label, intent, evidence} JSON. Keep a row only
                       if the teacher's label matches ground truth. The student TARGET is
                       the clean JSON under a zero-shot prompt (no CoT) -> sft_*.jsonl
   -> train_lora.py    LoRA fine-tune the base model on the SFT data (PEFT, r=16, 3 epochs).
                       Output: lora_out/lora_adapter/ + training_log.{json,csv}
   -> draw_training_curve.py   plot the loss history
```

Distillation transfers the few-shot CoT teacher's reasoning quality into a student that
emits schema-valid JSON directly, at zero chain-of-thought inference cost.

**4. Robustness evaluation** (`evaluation/`, GPU)
From the held-out test split, build five aligned test sets (300 phishing + 300 benign each;
**only phishing is perturbed**, so the robustness gap is directly comparable):

| Test set | Built by | Attack |
|---|---|---|
| clean | `perturb_cpu.py` | none (baseline) |
| typo | `perturb_cpu.py` | char-level typo noise (DeepWordBug-equivalent) |
| urlobf | `perturb_cpu.py` | URL obfuscation (homoglyph, brand-in-subdomain, `@` trick) |
| paraphrase | `perturb_paraphrase.py` | base model rewrites the body, intent preserved |
| bayesian | `find_bayesian_poison.py` | naturally Bayesian-poisoned phishing from the corpus |

`eval_matrix.py` then runs four methods - `zero_shot`, `fewshot_cot`, `lora`, and `main`
(lora + Hybrid Layer 1) - over all five sets and writes the F1 / robustness-gap matrices.

## Installation

Two dependency sets (see the pinned files for exact versions and rationale):

```bash
# CPU stages (preprocess, prefilter, CPU perturbations, plots) - any OS
pip install -r requirements.txt

# GPU stages (distillation, LoRA training, paraphrase, matrix eval)
# Linux + NVIDIA CUDA 12.4 only; vLLM is not published for Windows/macOS.
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-gpu.txt
```

The pins (`torch==2.5.1`, `vllm==0.7.3`, `transformers==4.48.3`, `peft==0.19.1`,
`accelerate==1.0.1`) are the exact set used for the released results and coexist in one
environment. TRL is intentionally omitted: it needs `transformers>=4.49`, which conflicts
with vLLM 0.7.3, so training uses `transformers.Trainer` + PEFT directly.

## Reproducing

1. **Data**: download the [Nazario Phishing Corpus](https://monkey.org/~jose/phishing/)
   (`phishing2.mbox`, `phishing3.mbox`) and
   [SpamAssassin easy_ham](https://spamassassin.apache.org/old/publiccorpus/), place them
   under `data/nazario/` and `data/spamassassin/`, then run `data/preprocess.py`.
2. **Layer 1 features**: `prefilter/prefilter.py` (CPU only).
3. **LoRA fine-tuning** (GPU): `training/split_dataset.py` -> `training/distill_sft.py`
   (teacher distillation via vLLM) -> `training/train_lora.py`
   (PEFT, r=16, ~0.52% trainable params, fits on a 24 GB RTX 4090).
4. **Robustness evaluation** (GPU): `evaluation/perturb_cpu.py`,
   `evaluation/perturb_paraphrase.py`, `evaluation/find_bayesian_poison.py` to build the
   test sets, then `evaluation/eval_matrix.py` for the full method x test-set matrix.

Environment used for the GPU stage: Linux + RTX 4090. The early prototype in
`experiments/ollama_prototype/` ran on Ollama (Q4_K_M GGUF) on an RTX 4070 Laptop GPU.

## Notes & limitations

- Source corpora are from 2004-2007; the adversarial test sets (LLM paraphrase etc.)
  are used to close the gap to AI-era phishing.
- Preprocessing keeps only subject / sender / body / urls, so Layer 1 covers sender-string
  anomalies but not full RFC822 header analysis (Received chain, SPF, DKIM).
- Dataset files are not redistributed here; both corpora are publicly available at the
  links above.

## License

Code is released under the [Apache License 2.0](LICENSE).
The Nazario and SpamAssassin corpora retain their original terms.
