# Phase C1 - train / val / test split

Source: 6,197 rows. Seed: 20250530. Partitions disjoint by id; test/val balanced 1:1; train balanced by down-sampling phishing.

| Partition | Phishing | Benign | Total | Role |
|---|---:|---:|---:|---|
| train | 2,100 | 2,100 | 4,200 | SFT target gen (C2) + LoRA fit (C3) |
| val | 100 | 100 | 200 | training-curve monitoring |
| test | 300 | 300 | 600 | held out for Phase D (all 4 methods) |
