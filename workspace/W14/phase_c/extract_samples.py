"""Phase C — pick 3 representative samples (1 phishing, 1 benign, 1 BEC) from the
parquet built in Phase A, format them for pasting into OpenWebUI user message,
and save each to phase_c/samples/.

Selection criteria:
    phishing: NOT in BEC subset, has >=1 URL, 150 <= n_tokens <= 500
    benign  : 80 <= n_tokens <= 400, no obvious meta-mention of "spam"/"corpus"
    bec     : intent_hint == "BEC", 150 <= n_tokens <= 500

Reproducible via fixed seed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
PARQUET = ROOT.parent / "phase_a" / "outputs" / "preprocessed.parquet"
OUT_DIR = ROOT / "samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_BODY_CHARS = 1500  # truncate so each sample fits well inside 4096 ctx


def truncate_body(body: str, limit: int = MAX_BODY_CHARS) -> str:
    if len(body) <= limit:
        return body
    return body[:limit].rstrip() + " […truncated]"


def format_for_paste(row: pd.Series) -> str:
    body = truncate_body(row["body"] or "")
    subject = row["subject"] or "(no subject)"
    sender = row["sender"] or "(no sender)"
    return f"Subject: {subject}\nFrom: {sender}\nBody:\n{body}\n"


def pick_phishing(df: pd.DataFrame) -> pd.Series:
    pool = df[
        (df.label == "phishing")
        & (df.intent_hint != "BEC")
        & (df.n_tokens.between(150, 500))
        & (df.n_urls >= 1)
    ]
    return pool.sample(1, random_state=SEED).iloc[0]


def pick_benign(df: pd.DataFrame) -> pd.Series:
    pool = df[
        (df.label == "benign")
        & (df.n_tokens.between(80, 400))
    ]
    # avoid SA meta-emails that talk about spam corpus itself
    meta_re = re.compile(r"\b(spamassassin|public corpus|ham folder)\b", re.I)
    pool = pool[~pool.body.str.contains(meta_re, regex=True, na=False)]
    return pool.sample(1, random_state=SEED).iloc[0]


def pick_borderline(df: pd.DataFrame) -> pd.Series:
    """Borderline / label-noise case: subject hits BEC keyword (esp. CEO),
    body length suggests legitimate marketing — useful for testing whether the
    model can override a noisy keyword cue. Nazario 2004-2007 has very few real
    BEC samples since BEC as an attack class took off post-2015."""
    borderline_re = re.compile(r"\b(ceo|chairman|president)\b", re.IGNORECASE)
    pool = df[
        (df.intent_hint == "BEC")
        & (df.subject.fillna("").str.contains(borderline_re, regex=True, na=False))
        & (df.n_tokens > 300)
    ]
    if pool.empty:
        pool = df[df.intent_hint == "BEC"]
    return pool.sample(1, random_state=SEED).iloc[0]


def pick_malware(df: pd.DataFrame) -> pd.Series:
    """Malware-delivery phishing: body mentions attachment / executable / download."""
    malware_re = re.compile(
        r"\b(attached|attachment|please open|\.exe|\.zip|\.scr|"
        r"invoice attached|scan attached|delivery notice|see attached|"
        r"open the file|download (the )?file)\b",
        re.IGNORECASE,
    )
    pool = df[
        (df.label == "phishing")
        & (df.intent_hint != "BEC")
        & (df.n_tokens.between(120, 450))
        & (df.body.fillna("").str.contains(malware_re, regex=True, na=False))
    ]
    return pool.sample(1, random_state=SEED).iloc[0]


def write_sample(idx: int, label: str, row: pd.Series) -> dict:
    fname = f"{idx:02d}_{label}.txt"
    path = OUT_DIR / fname
    block = format_for_paste(row)
    path.write_text(block, encoding="utf-8")
    return {
        "file": fname,
        "id": row["id"],
        "source": row["source"],
        "label": row["label"],
        "intent_hint": row["intent_hint"],
        "n_tokens": int(row["n_tokens"]),
        "n_urls": int(row["n_urls"]),
        "subject": (row["subject"] or "")[:80],
    }


def main():
    print(f"loading {PARQUET} ...")
    df = pd.read_parquet(PARQUET)
    print(f"  {len(df)} rows total")

    picks = [
        ("phishing", pick_phishing(df)),
        ("benign", pick_benign(df)),
        ("borderline", pick_borderline(df)),
        ("malware", pick_malware(df)),
    ]

    manifest = []
    for i, (label, row) in enumerate(picks, start=1):
        info = write_sample(i, label, row)
        manifest.append(info)
        print()
        print(f"=== Sample {i}: {label.upper()} ===")
        print(f"  file:    samples/{info['file']}")
        print(f"  id:      {info['id']}  ({info['source']})")
        print(f"  tokens:  {info['n_tokens']}, urls: {info['n_urls']}")
        print(f"  subject: {info['subject']}")

    (OUT_DIR.parent / "samples_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print()
    print(f"wrote manifest: phase_c/samples_manifest.json")


if __name__ == "__main__":
    main()
