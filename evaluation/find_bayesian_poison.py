"""Identify Bayesian-poisoning natural-evasion samples.

The prototype evaluation found that some 2005-2007 phishing emails evade an LLM classifier
by padding the body with unrelated literary / narrative text, diluting the
statistical salience of the phishing tokens (failure mode F5). Unlike the three
synthetic perturbations, this evasion already exists naturally in the corpus.

This script does NOT generate anything. It scans the held-out test phishing
samples and scores each for Bayesian-poisoning characteristics, so we can see
how many such samples exist and decide whether they form a standalone evasion
category in the robustness matrix.

Heuristic signals (all CPU, rule-based) of a poisoned phishing email:
  - long body (lots of room for padding)
  - low phishing-keyword density (signal diluted relative to length)
  - presence of long narrative runs with few phishing cues

Each phishing sample gets a poison_score; those above --threshold are flagged.
If enough are flagged, they become testset_bayesian.parquet (flagged phishing
+ original benign), parallel to the synthetic perturbation test sets.

Input (under --indir, default ./outputs):
    testset_clean.parquet
Outputs (under --out, default ./outputs):
    bayesian_poison_candidates.parquet   per-phishing scores + flag, for inspection
    bayesian_poison_summary.md/.json            count at several thresholds
    testset_bayesian.parquet        ONLY written if --emit and >= --min-keep flagged

Local run (CPU):
    python find_bayesian_poison.py
    python find_bayesian_poison.py --emit        # also write the test set
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

# phishing / social-engineering cue words; density of these vs body length is
# the core signal. Lowercased substring match.
PHISH_CUES = [
    "verify", "account", "password", "login", "log in", "sign in", "suspend",
    "confirm", "update", "security", "click", "urgent", "immediately", "bank",
    "credit", "card", "ssn", "social security", "limited", "unauthorized",
    "fraud", "restrict", "validate", "expire", "billing", "payment", "invoice",
]

# words typical of padded literary / narrative filler (rough proxy)
NARRATIVE_HINTS = [
    " the ", " and ", " was ", " were ", " had ", " his ", " her ", " they ",
    " which ", " that ", " of the ", " in the ", " on the ", " with ",
]


def poison_features(body: str) -> dict:
    b = (body or "").lower()
    n_chars = len(b)
    n_words = len(b.split())
    cue_hits = sum(b.count(c) for c in PHISH_CUES)
    cue_density = cue_hits / n_words if n_words else 0.0
    narrative_hits = sum(b.count(h) for h in NARRATIVE_HINTS)
    narrative_density = narrative_hits / n_words if n_words else 0.0
    return {
        "n_chars": n_chars,
        "n_words": n_words,
        "cue_hits": cue_hits,
        "cue_density": round(cue_density, 4),
        "narrative_density": round(narrative_density, 4),
    }


def poison_score(f: dict, long_words: int) -> float:
    """Higher = more poison-like. Long body + low cue density + narrative
    padding. Score is a transparent additive heuristic in [0, ~4]."""
    score = 0.0
    if f["n_words"] >= long_words:
        score += 1.5
    if f["n_words"] >= long_words * 2:
        score += 0.5
    if f["cue_density"] < 0.01:
        score += 1.5
    elif f["cue_density"] < 0.02:
        score += 0.75
    if f["narrative_density"] > 0.08:
        score += 1.0
    return round(score, 2)


def main():
    here = Path(__file__).resolve()
    default_indir = here.parent / "outputs"

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", default=str(default_indir))
    ap.add_argument("--out", default=str(default_indir))
    ap.add_argument("--long-words", type=int, default=250,
                    help="word count considered 'long' body")
    ap.add_argument("--threshold", type=float, default=3.0,
                    help="poison_score at/above which a sample is flagged")
    ap.add_argument("--min-keep", type=int, default=20,
                    help="minimum flagged samples to justify writing the test set")
    ap.add_argument("--emit", action="store_true",
                    help="also write testset_bayesian.parquet if >= min-keep flagged")
    args = ap.parse_args()

    indir = Path(args.indir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] reading {indir / 'testset_clean.parquet'} ...")
    df = pd.read_parquet(indir / "testset_clean.parquet")
    phishing = df[df.label == "phishing"].copy().reset_index(drop=True)
    benign = df[df.label == "benign"].copy()
    print(f"  phishing={len(phishing)}  benign={len(benign)}")

    print("[2/3] scoring phishing for Bayesian-poisoning traits ...")
    feats = phishing["body"].apply(lambda b: poison_features(str(b)))
    fdf = pd.DataFrame(list(feats))
    fdf["poison_score"] = fdf.apply(lambda r: poison_score(r, args.long_words), axis=1)
    cand = pd.concat([phishing[["id"]].reset_index(drop=True), fdf], axis=1)
    cand["flagged"] = cand["poison_score"] >= args.threshold
    cand.to_parquet(out_dir / "bayesian_poison_candidates.parquet", index=False)

    # count at several thresholds for transparency
    counts = {f"score_ge_{t}": int((cand["poison_score"] >= t).sum())
              for t in (1.5, 2.0, 2.5, 3.0, 3.5)}
    n_flagged = int(cand["flagged"].sum())

    print("[3/3] writing summary ...")
    summary = {
        "n_phishing": len(phishing),
        "long_words": args.long_words,
        "threshold": args.threshold,
        "n_flagged": n_flagged,
        "counts_by_threshold": counts,
        "median_cue_density_all": round(float(cand["cue_density"].median()), 4),
        "median_cue_density_flagged": round(
            float(cand[cand.flagged]["cue_density"].median()), 4) if n_flagged else None,
    }
    (out_dir / "bayesian_poison_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Bayesian-poisoning natural-evasion candidates", "",
        f"Scanned {len(phishing)} test phishing samples. A sample is flagged when "
        f"poison_score >= {args.threshold} (long body, low phishing-cue density, "
        "narrative padding).", "",
        "| poison_score threshold | flagged count |",
        "|---:|---:|",
    ]
    for t in (1.5, 2.0, 2.5, 3.0, 3.5):
        md.append(f"| {t} | {counts[f'score_ge_{t}']} |")
    md += ["",
           f"At the chosen threshold {args.threshold}, **{n_flagged}** samples are flagged."]
    (out_dir / "bayesian_poison_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    emitted = False
    if args.emit and n_flagged >= args.min_keep:
        flagged_ids = set(cand[cand.flagged]["id"])
        poisoned = phishing[phishing["id"].isin(flagged_ids)].copy()
        poisoned["perturbation"] = "bayesian"
        testset = pd.concat([poisoned, benign], ignore_index=True)
        testset.to_parquet(out_dir / "testset_bayesian.parquet", index=False)
        emitted = True

    print()
    print("\n".join(md))
    print()
    print(f"  wrote {out_dir / 'bayesian_poison_candidates.parquet'}")
    print(f"  wrote {out_dir / 'bayesian_poison_summary.md'} / .json")
    if emitted:
        print(f"  wrote {out_dir / 'testset_bayesian.parquet'} "
              f"({n_flagged} phishing + {len(benign)} benign)")
    elif args.emit:
        print(f"  [skip] only {n_flagged} flagged (< min-keep {args.min_keep}); "
              "test set not written")


if __name__ == "__main__":
    main()
