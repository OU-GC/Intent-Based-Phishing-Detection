# Phase D1a - CPU adversarial perturbations

Perturbations applied to phishing only (300 samples); benign (300) carried through unchanged. Seed 20250531.

| Test set | Composition | Perturbation |
|---|---|---|
| testset_clean | 300 phishing + 300 benign | none (baseline) |
| testset_typo | 300 phishing + 300 benign | char-level typo, frac=0.15, avg 31.9 words/email changed |
| testset_urlobf | 300 phishing + 300 benign | URL obfuscation, avg 1.46 URLs/email rewritten |
