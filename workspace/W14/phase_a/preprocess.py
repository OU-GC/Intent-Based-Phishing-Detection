"""Phase A preprocessing: Nazario phishing + SpamAssassin ham -> parquet + Table I.

Inputs:
    data/nazario/*.mbox            phishing emails (Nazario corpus)
    data/spamassassin/<extracted>  benign emails (one file per message)

Outputs:
    outputs/preprocessed.parquet   columns: id, source, label, intent_hint,
                                            subject, sender, body, urls,
                                            n_tokens, n_chars, n_urls
    outputs/table1.md              Table I markdown for the W14 report
    outputs/table1.json            same numbers as JSON for build_word.py
"""

from __future__ import annotations

import email
import json
import mailbox
import re
from email import policy
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).parent
NAZARIO_DIR = ROOT / "data" / "nazario"
SPAM_DIR = ROOT / "data" / "spamassassin"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)
BEC_KEYWORDS = re.compile(
    r"\b(invoice|payroll|wire\s+transfer|wire-transfer|ceo|urgent\s+payment|"
    r"payment\s+request|w-?2|direct\s+deposit|gift\s+card)\b",
    re.IGNORECASE,
)


def extract_body(msg: email.message.Message) -> str:
    """Return best-effort plain text body. Prefers text/plain; falls back to
    BeautifulSoup-stripped text/html. Handles multipart recursively."""
    if msg.is_multipart():
        plains, htmls = [], []
        for part in msg.walk():
            if part.is_multipart():
                continue
            ctype = part.get_content_type()
            try:
                payload = part.get_content()
            except Exception:
                raw = part.get_payload(decode=True)
                if raw is None:
                    continue
                charset = part.get_content_charset() or "utf-8"
                try:
                    payload = raw.decode(charset, errors="replace")
                except (LookupError, TypeError):
                    payload = raw.decode("utf-8", errors="replace")
            if not isinstance(payload, str):
                continue
            if ctype == "text/plain":
                plains.append(payload)
            elif ctype == "text/html":
                htmls.append(payload)
        if plains:
            return "\n".join(plains)
        if htmls:
            return BeautifulSoup("\n".join(htmls), "html.parser").get_text(" ", strip=True)
        return ""
    # single part
    try:
        payload = msg.get_content()
    except Exception:
        raw = msg.get_payload(decode=True)
        if raw is None:
            return ""
        charset = msg.get_content_charset() or "utf-8"
        try:
            payload = raw.decode(charset, errors="replace")
        except (LookupError, TypeError):
            payload = raw.decode("utf-8", errors="replace")
    if not isinstance(payload, str):
        return ""
    if msg.get_content_type() == "text/html":
        return BeautifulSoup(payload, "html.parser").get_text(" ", strip=True)
    return payload


def email_to_record(msg: email.message.Message, source: str, label: str, idx: str) -> dict:
    subject = (msg.get("Subject") or "").strip()
    sender = (msg.get("From") or "").strip()
    body = extract_body(msg)
    body = re.sub(r"\s+", " ", body).strip()
    urls = URL_RE.findall(body) + URL_RE.findall(subject)
    is_bec = label == "phishing" and bool(BEC_KEYWORDS.search(subject + " " + body[:2000]))
    return {
        "id": idx,
        "source": source,
        "label": label,
        "intent_hint": "BEC" if is_bec else ("phishing" if label == "phishing" else "benign"),
        "subject": subject,
        "sender": sender,
        "body": body,
        "urls": urls,
        "n_tokens": len(body.split()),
        "n_chars": len(body),
        "n_urls": len(urls),
    }


def load_nazario() -> list[dict]:
    records = []
    files = sorted(NAZARIO_DIR.glob("*.mbox"))
    if not files:
        print(f"  [warn] no mbox files under {NAZARIO_DIR}")
    for mbox_path in files:
        print(f"  reading {mbox_path.name} ...")
        mbox = mailbox.mbox(str(mbox_path), factory=lambda f: email.message_from_binary_file(f, policy=policy.default))
        for i, msg in enumerate(mbox):
            try:
                records.append(email_to_record(msg, source=mbox_path.stem, label="phishing", idx=f"{mbox_path.stem}_{i:05d}"))
            except Exception as e:
                print(f"    [skip] {mbox_path.name}#{i}: {type(e).__name__}: {e}")
        mbox.close()
    return records


def load_spamassassin() -> list[dict]:
    records = []
    if not SPAM_DIR.exists():
        print(f"  [warn] {SPAM_DIR} missing")
        return records
    files = [p for p in SPAM_DIR.rglob("*") if p.is_file() and not p.name.startswith("cmds")
             and p.suffix.lower() not in {".tar", ".bz2", ".gz", ".zip"}]
    print(f"  found {len(files)} candidate files under {SPAM_DIR}")
    for i, fp in enumerate(files):
        try:
            with open(fp, "rb") as fh:
                msg = email.message_from_binary_file(fh, policy=policy.default)
            records.append(email_to_record(msg, source=f"spamassassin_{fp.parent.name}", label="benign", idx=f"sa_{i:05d}"))
        except Exception as e:
            print(f"    [skip] {fp.name}: {type(e).__name__}: {e}")
    return records


def build_table1(df: pd.DataFrame) -> tuple[str, dict]:
    def row(name: str, sub: pd.DataFrame, phishing_only=False, benign_only=False):
        if phishing_only:
            phishing = len(sub[sub.label == "phishing"])
            benign = 0
        elif benign_only:
            phishing = 0
            benign = len(sub[sub.label == "benign"])
        else:
            phishing = len(sub[sub.label == "phishing"])
            benign = len(sub[sub.label == "benign"])
        total = phishing + benign
        avg_tok = sub["n_tokens"].mean() if len(sub) else 0.0
        return {"name": name, "phishing": phishing, "benign": benign, "total": total, "avg_tokens": round(avg_tok, 1)}

    nazario = df[df.source.str.startswith("phishing")]
    sa = df[df.source.str.startswith("spamassassin")]
    bec = df[df.intent_hint == "BEC"]

    rows = [
        row("Nazario corpus [14]", nazario, phishing_only=True),
        row("SpamAssassin ham", sa, benign_only=True),
        row("BEC subset (subject-filtered)", bec, phishing_only=True),
    ]
    total_phish = len(df[df.label == "phishing"])
    total_benign = len(df[df.label == "benign"])
    total_all = total_phish + total_benign
    rows.append({"name": "Total", "phishing": total_phish, "benign": total_benign,
                 "total": total_all, "avg_tokens": round(df["n_tokens"].mean(), 1)})

    md = ["| Source | Phishing | Benign | Total | Avg tokens |",
          "|---|---:|---:|---:|---:|"]
    for r in rows:
        bn = "—" if r["benign"] == 0 and r["name"] != "Total" else f"{r['benign']:,}"
        ph = "—" if r["phishing"] == 0 and r["name"] != "Total" else f"{r['phishing']:,}"
        md.append(f"| {r['name']} | {ph} | {bn} | {r['total']:,} | {r['avg_tokens']} |")
    return "\n".join(md), {"rows": rows}


def main():
    print("[1/4] loading Nazario phishing ...")
    phishing_records = load_nazario()
    print(f"  -> {len(phishing_records)} phishing emails")

    print("[2/4] loading SpamAssassin ham ...")
    benign_records = load_spamassassin()
    print(f"  -> {len(benign_records)} benign emails")

    df = pd.DataFrame(phishing_records + benign_records)
    print(f"[3/4] DataFrame shape: {df.shape}")
    parquet_path = OUT_DIR / "preprocessed.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"  wrote {parquet_path}")

    print("[4/4] building Table I ...")
    md, data = build_table1(df)
    (OUT_DIR / "table1.md").write_text(md, encoding="utf-8")
    (OUT_DIR / "table1.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print()
    print(md)
    print()
    print(f"  wrote {OUT_DIR / 'table1.md'}")
    print(f"  wrote {OUT_DIR / 'table1.json'}")


if __name__ == "__main__":
    main()
