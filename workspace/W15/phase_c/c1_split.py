"""W15 Phase C1 - stratified train / val / test split.

Splits the W14 preprocessed corpus into three disjoint, label-stratified
partitions that stay FIXED for the rest of W15:

  test   held out for Phase D; ALL four methods (zero-shot, few-shot CoT,
         LoRA, LoRA+Hybrid L1) are evaluated on this exact set so the
         robustness matrix is comparable across methods.
  val    used during LoRA training for early-stopping / curve monitoring.
  train  used to generate SFT targets (C2) and fine-tune the LoRA (C3).
         The majority class (phishing) is down-sampled to the benign count
         so training is balanced and free of majority-class bias.

The split is reproducible (fixed seed) and the three partitions never share
an id. test/val are balanced 1:1 by class; train is balanced by down-sampling.

This stage is CPU-only, performs NO network access, and writes ONLY under
--out.

Input:
    --input   data/preprocessed.parquet   (W14 Phase A output)
Outputs (under --out, default ./outputs):
    train.parquet, val.parquet, test.parquet
    split_summary.md / split_summary.json   class counts + parameters
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def stratified_take(pool: pd.DataFrame, n_per_class: int, seed: int) -> pd.DataFrame:
    """Take n_per_class rows of each label from pool (without replacement)."""
    parts = []
    for label in ("phishing", "benign"):
        sub = pool[pool["label"] == label]
        if len(sub) < n_per_class:
            raise ValueError(
                f"not enough '{label}' rows: need {n_per_class}, have {len(sub)}")
        parts.append(sub.sample(n_per_class, random_state=seed))
    return pd.concat(parts)


def main():
    here = Path(__file__).resolve()
    default_input = here.parent / "data" / "preprocessed.parquet"

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(default_input),
                    help="preprocessed.parquet (default: %(default)s)")
    ap.add_argument("--out", default=str(here.parent / "outputs"),
                    help="output directory (default: %(default)s)")
    ap.add_argument("--test-per-class", type=int, default=300,
                    help="held-out test rows per class (default: %(default)s)")
    ap.add_argument("--val-per-class", type=int, default=100,
                    help="validation rows per class (default: %(default)s)")
    ap.add_argument("--train-per-class", type=int, default=0,
                    help="train rows per class; 0 = use all remaining benign and "
                         "down-sample phishing to match (default: balanced max)")
    ap.add_argument("--seed", type=int, default=20250530,
                    help="random seed for reproducibility (default: %(default)s)")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] reading {in_path} ...")
    df = pd.read_parquet(in_path)
    df = df.drop_duplicates(subset="id").reset_index(drop=True)
    counts = dict(df["label"].value_counts())
    print(f"  {len(df):,} rows  (phishing={counts.get('phishing', 0):,}, "
          f"benign={counts.get('benign', 0):,})")

    # carve out test, then val, from the remaining pool -- disjoint by id
    print("[2/4] carving test / val (balanced 1:1, fixed seed) ...")
    test = stratified_take(df, args.test_per_class, args.seed)
    rest = df[~df["id"].isin(set(test["id"]))]
    val = stratified_take(rest, args.val_per_class, args.seed)
    train_pool = rest[~rest["id"].isin(set(val["id"]))]

    print("[3/4] building balanced train split ...")
    benign_left = int((train_pool["label"] == "benign").sum())
    phish_left = int((train_pool["label"] == "phishing").sum())
    if args.train_per_class > 0:
        n_train = min(args.train_per_class, benign_left, phish_left)
    else:
        n_train = min(benign_left, phish_left)  # balanced, use all minority
    train = stratified_take(train_pool, n_train, args.seed)

    # sanity: partitions must be pairwise disjoint
    ids_t, ids_v, ids_tr = set(test["id"]), set(val["id"]), set(train["id"])
    assert not (ids_t & ids_v) and not (ids_t & ids_tr) and not (ids_v & ids_tr), \
        "partitions overlap -- split is not disjoint"

    print("[4/4] writing partitions + summary ...")
    for name, part in (("train", train), ("val", val), ("test", test)):
        part = part.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        part.to_parquet(out_dir / f"{name}.parquet", index=False)

    def class_counts(part):
        c = part["label"].value_counts().to_dict()
        return {"phishing": int(c.get("phishing", 0)),
                "benign": int(c.get("benign", 0)), "total": int(len(part))}

    summary = {
        "seed": args.seed,
        "source_total": int(len(df)),
        "params": {"test_per_class": args.test_per_class,
                   "val_per_class": args.val_per_class,
                   "train_per_class": n_train},
        "partitions": {"train": class_counts(train),
                       "val": class_counts(val),
                       "test": class_counts(test)},
    }
    (out_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Phase C1 - train / val / test split",
        "",
        f"Source: {len(df):,} rows. Seed: {args.seed}. "
        "Partitions disjoint by id; test/val balanced 1:1; train balanced by "
        "down-sampling phishing.",
        "",
        "| Partition | Phishing | Benign | Total | Role |",
        "|---|---:|---:|---:|---|",
        f"| train | {class_counts(train)['phishing']:,} | {class_counts(train)['benign']:,} | {class_counts(train)['total']:,} | SFT target gen (C2) + LoRA fit (C3) |",
        f"| val | {class_counts(val)['phishing']:,} | {class_counts(val)['benign']:,} | {class_counts(val)['total']:,} | training-curve monitoring |",
        f"| test | {class_counts(test)['phishing']:,} | {class_counts(test)['benign']:,} | {class_counts(test)['total']:,} | held out for Phase D (all 4 methods) |",
    ]
    (out_dir / "split_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print()
    print("\n".join(md))
    print()
    for name in ("train", "val", "test"):
        print(f"  wrote {out_dir / (name + '.parquet')}")
    print(f"  wrote {out_dir / 'split_summary.md'}")
    print(f"  wrote {out_dir / 'split_summary.json'}")


if __name__ == "__main__":
    main()
