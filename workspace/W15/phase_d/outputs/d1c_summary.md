# Phase D1c - Bayesian-poisoning natural-evasion candidates

Scanned 300 test phishing samples. A sample is flagged when poison_score >= 3.0 (long body, low phishing-cue density, narrative padding).

| poison_score threshold | flagged count |
|---:|---:|
| 1.5 | 140 |
| 2.0 | 82 |
| 2.5 | 72 |
| 3.0 | 32 |
| 3.5 | 0 |

At the chosen threshold 3.0, **32** samples are flagged.
