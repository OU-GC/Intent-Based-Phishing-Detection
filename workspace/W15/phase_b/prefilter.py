"""W15 Phase B - Hybrid Layer 1: deterministic pre-filter + feature augmentation.

Reads the W14 preprocessed corpus and, for every email, derives a set of
*deterministic* (regex / string-rule based, no model) signals that a phishing
campaign tends to leave behind:

  B1.1  URL extraction + obfuscation detection
        (homoglyph / IDN punycode, lookalike brand domains, IP-literal hosts,
         userinfo "@" trick, deep brand-in-subdomain, shorteners, risky TLDs)
  B1.2  Sender anomaly analysis
        (freemail-claiming-brand, display-name vs domain mismatch,
         auto-generated / reference-number local parts -- e.g. the F5
         `refnumber_*@bbt.com` pattern observed in W14 Phase D)
  B1.3  Social-engineering keyword / semantic features
        (urgency, credential request, financial/BEC lure, threat, generic
         greeting, click bait, attachment lure)

Then (B2) it folds those structured features back together with the original
email into an `augmented_input` text block -- the exact thing Layer 2 (the LLM
intent analyzer) consumes for the "LoRA + Hybrid L1" main-system condition in
W15 Phase D.

This stage is CPU-only and depends on nothing beyond pandas (+ a parquet
engine). It performs NO network access and writes ONLY under --out.

Inputs:
    --input   preprocessed.parquet   (W14 Phase A output; columns include
                                       label, subject, sender, body, urls)
Outputs (under --out, default ./outputs):
    prefiltered.parquet        original columns + Layer-1 feature columns
                               + layer1_summary + augmented_input
    layer1_feature_stats.md    per-class (phishing vs benign) flag prevalence
    layer1_feature_stats.json  same numbers, machine-readable
    layer1_threshold_sweep.md  Layer-1-only risk-score baseline (PR sweep)

Header-depth note: the W14 preprocessing kept only subject/sender/body/urls,
so Received-chain / SPF / DKIM analysis is out of scope here and listed as a
W15 limitation. Sender-string anomalies (which cover the F5 finding) are fully
covered.
"""

from __future__ import annotations

import argparse
import json
import re
from email.utils import parseaddr
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Reference lexicons / lists
# --------------------------------------------------------------------------- #

# Brands commonly impersonated in phishing. Used for lookalike-domain and
# display-name-vs-domain mismatch detection. Lowercase, no TLD.
BRANDS = [
    "paypal", "ebay", "apple", "microsoft", "amazon", "google", "facebook",
    "netflix", "linkedin", "instagram", "dropbox", "docusign", "adobe",
    "bankofamerica", "wellsfargo", "chase", "citibank", "citi", "hsbc",
    "barclays", "santander", "americanexpress", "amex", "visa", "mastercard",
    "dhl", "fedex", "ups", "usps", "irs", "intuit", "outlook", "office365",
]

# Free webmail providers. A "brand" display name from one of these is a classic
# spoof tell (e.g. "PayPal Support <random@gmail.com>").
FREEMAIL = {
    "gmail.com", "googlemail.com", "yahoo.com", "ymail.com", "hotmail.com",
    "outlook.com", "live.com", "msn.com", "aol.com", "icloud.com", "me.com",
    "mail.com", "gmx.com", "gmx.net", "yandex.com", "yandex.ru",
    "protonmail.com", "proton.me", "zoho.com",
}

# URL shorteners hide the true destination.
SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "rebrand.ly", "cutt.ly", "shorturl.at", "rb.gy", "tiny.cc",
}

# TLDs over-represented in abuse feeds. Conservative list; presence is a weak
# signal, not a verdict.
RISKY_TLDS = {
    "zip", "mov", "xyz", "top", "tk", "ml", "ga", "cf", "gq", "su", "click",
    "link", "work", "fit", "country", "kim", "science", "party", "gdn",
    "review", "loan", "men", "stream", "download",
}

# leetspeak / homoglyph folding for ASCII lookalike detection
_LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s",
                       "7": "t", "8": "b", "9": "g", "$": "s", "@": "a"})

# Social-engineering lexicons (compiled as word-boundary alternations).
SE_LEXICONS: dict[str, list[str]] = {
    "urgency": [
        "urgent", "immediately", "right away", "as soon as possible", "asap",
        "action required", "act now", "expires?", "expiring", "within 24 hours",
        "within 48 hours", "final notice", "last warning", "time[- ]sensitive",
        "do not delay", "limited time",
    ],
    "credential_request": [
        "verify your account", "verify your identity", "confirm your account",
        "update your (?:account|information|details|payment)", "log ?in",
        "sign ?in", "reset your password", "password", "username", "credential",
        "click (?:here|the link|below)", "validate your", "re-?activate",
        "unlock your account",
    ],
    "financial_lure": [
        "wire transfer", "bank transfer", "invoice", "payment", "payroll",
        "direct deposit", "gift card", "w-?2", "purchase order", "remittance",
        "refund", "billing", "tax", "account number", "routing number",
    ],
    "threat": [
        "suspend(?:ed|ing)?", "terminat(?:e|ed|ion)", "lock(?:ed)?",
        "deactivat(?:e|ed)", "unauthorized", "fraud", "legal action",
        "penalt(?:y|ies)", "restrict(?:ed)?", "closed", "compromised",
    ],
    "generic_greeting": [
        "dear customer", "dear user", "dear valued (?:customer|member)",
        "dear account holder", "dear member", "dear sir/madam", "dear client",
    ],
    "attachment_lure": [
        "see attach(?:ed|ment)", "open the attach", "download the (?:file|document|attachment)",
        "view (?:document|invoice|receipt)", "scanned document", "\\.zip", "\\.docm",
    ],
}

URL_RE = re.compile(
    r"\b(?:https?://|www\.)[^\s<>\"'\)\]]+",
    re.IGNORECASE,
)
IP_HOST_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
DIGIT_RUN_RE = re.compile(r"\d{5,}")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def _compile_lexicons() -> dict[str, re.Pattern]:
    out = {}
    for name, terms in SE_LEXICONS.items():
        # terms may already contain regex; wrap in a non-capturing alternation
        out[name] = re.compile("|".join(f"(?:{t})" for t in terms), re.IGNORECASE)
    return out


LEX = _compile_lexicons()


def _fold(s: str) -> str:
    """Lowercase + leetspeak-fold + strip non-alphanumerics for lookalike cmp."""
    return re.sub(r"[^a-z0-9]", "", s.lower().translate(_LEET))


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _registered_domain(host: str) -> str:
    """Naive eTLD+1 (good enough for these corpora; no PSL dependency)."""
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def _host_labels_match_brand(host: str) -> str | None:
    """Return the brand a host's labels imitate via leetspeak/typo, else None.
    Skips exact legitimate matches (those are not lookalikes)."""
    labels = host.split(".")
    for label in labels:
        folded = _fold(label)
        if not folded:
            continue
        for brand in BRANDS:
            if folded == brand:
                continue  # legitimate exact brand label
            if brand in folded and label.lower() != brand:
                return brand  # brand embedded with extra/altered chars
            if abs(len(folded) - len(brand)) <= 2 and _levenshtein(folded, brand) <= 1:
                return brand  # typo-squat (paypa1 -> paypal)
    return None


# --------------------------------------------------------------------------- #
# B1.1  URL analysis
# --------------------------------------------------------------------------- #

def _host_of(url: str) -> str:
    u = url
    if "://" in u:
        u = u.split("://", 1)[1]
    # strip userinfo for host parsing (but caller flags its presence separately)
    if "@" in u.split("/", 1)[0]:
        u = u.split("@", 1)[1] + ("/" + u.split("/", 1)[1] if "/" in u else "")
    host = re.split(r"[/:?#]", u, 1)[0]
    return host.lower().strip(".")


def analyze_urls(text: str, stored: list[str] | None) -> dict:
    found = set(URL_RE.findall(text))
    if stored:
        found.update(str(u) for u in stored if u)
    urls = sorted(found)

    flags = {
        "url_homoglyph_idn": False,   # non-ascii or xn-- punycode host
        "url_lookalike_brand": False, # leetspeak/typo brand squat
        "url_ip_host": False,         # http://192.0.2.1/...
        "url_userinfo_at": False,     # http://paypal.com@evil.io
        "url_deep_subdomain": False,  # brand.com.evil.io / >=4 labels
        "url_shortener": False,
        "url_risky_tld": False,
    }
    lookalikes: list[str] = []

    for url in urls:
        if "@" in (url.split("://", 1)[-1].split("/", 1)[0]):
            flags["url_userinfo_at"] = True
        host = _host_of(url)
        if not host:
            continue
        if host.startswith("xn--") or "xn--" in host or any(ord(c) > 127 for c in host):
            flags["url_homoglyph_idn"] = True
        if IP_HOST_RE.match(host):
            flags["url_ip_host"] = True
        labels = host.split(".")
        if len(labels) >= 4:
            flags["url_deep_subdomain"] = True
        # brand appears in a non-registered position -> brand.com.evil.io
        reg = _registered_domain(host)
        for brand in BRANDS:
            if brand in ".".join(labels[:-2]) and brand not in reg:
                flags["url_deep_subdomain"] = True
        if reg in SHORTENERS:
            flags["url_shortener"] = True
        tld = labels[-1] if labels else ""
        if tld in RISKY_TLDS:
            flags["url_risky_tld"] = True
        brand = _host_labels_match_brand(host)
        if brand and reg not in (f"{brand}.com",):
            flags["url_lookalike_brand"] = True
            lookalikes.append(f"{host} (mimics '{brand}')")

    return {
        "n_urls_l1": len(urls),
        "url_obfuscated": any(flags.values()),
        "url_lookalikes": lookalikes,
        **flags,
    }


# --------------------------------------------------------------------------- #
# B1.2  Sender analysis
# --------------------------------------------------------------------------- #

def analyze_sender(sender: str) -> dict:
    display, addr = parseaddr(sender or "")
    addr = addr.lower()
    domain = addr.split("@", 1)[1] if "@" in addr else ""
    local = addr.split("@", 1)[0] if "@" in addr else ""
    reg = _registered_domain(domain) if domain else ""

    is_freemail = reg in FREEMAIL
    # display name claims a brand the sending domain doesn't back
    disp_brand = None
    disp_folded = _fold(display)
    for brand in BRANDS:
        if brand in disp_folded and brand not in _fold(domain):
            disp_brand = brand
            break
    name_domain_mismatch = bool(disp_brand) and (is_freemail or brand_not_in_domain(disp_brand, reg))

    # auto-generated / reference-number local part (F5: refnumber_*@bbt.com)
    auto_local = bool(
        local and (
            "refnumber" in local
            or local.startswith("ref_")
            or DIGIT_RUN_RE.search(local)
            or len(local) > 20
            or (sum(c.isdigit() for c in local) >= max(4, len(local) // 2))
        )
    )

    sender_risky_tld = reg.split(".")[-1] in RISKY_TLDS if reg else False

    return {
        "sender_domain": reg,
        "sender_freemail": is_freemail,
        "sender_name_domain_mismatch": name_domain_mismatch,
        "sender_brand_claimed": disp_brand or "",
        "sender_auto_localpart": auto_local,
        "sender_risky_tld": sender_risky_tld,
        "sender_missing": not bool(addr),
    }


def brand_not_in_domain(brand: str | None, reg: str) -> bool:
    return bool(brand) and brand not in reg


# --------------------------------------------------------------------------- #
# B1.3  Social-engineering keyword features
# --------------------------------------------------------------------------- #

def analyze_social(subject: str, body: str) -> dict:
    text = f"{subject}\n{body}"
    out = {}
    for name, pat in LEX.items():
        out[f"se_{name}"] = len(pat.findall(text))
    return out


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #

# transparent weights -> deterministic Layer-1 risk score (a *feature*, not a
# final verdict). Tunable; documented in the W15 report.
RISK_WEIGHTS = {
    "url_homoglyph_idn": 3, "url_lookalike_brand": 3, "url_ip_host": 2,
    "url_userinfo_at": 3, "url_deep_subdomain": 2, "url_shortener": 1,
    "url_risky_tld": 1,
    "sender_freemail": 1, "sender_name_domain_mismatch": 3,
    "sender_auto_localpart": 2, "sender_risky_tld": 1, "sender_missing": 1,
}
SE_RISK = {  # social cues contribute capped points if present
    "se_urgency": 1, "se_credential_request": 1, "se_financial_lure": 1,
    "se_threat": 1, "se_generic_greeting": 1, "se_attachment_lure": 1,
}

BOOL_FLAGS = list(RISK_WEIGHTS.keys())


def score_and_summarize(feat: dict) -> dict:
    score = 0
    triggered: list[str] = []
    for flag, w in RISK_WEIGHTS.items():
        if feat.get(flag):
            score += w
            triggered.append(flag)
    for se, w in SE_RISK.items():
        if feat.get(se, 0) > 0:
            score += w
            triggered.append(se)
    band = "HIGH" if score >= 6 else "MEDIUM" if score >= 3 else "LOW"

    lines = ["[DETERMINISTIC PRE-FILTER SIGNALS]"]
    lines.append(f"- URLs: {feat['n_urls_l1']}"
                 + (f" (obfuscated: {len(feat['url_lookalikes'])} lookalike)" if feat["url_obfuscated"] else ""))
    if feat["url_lookalikes"]:
        lines.append("- Lookalike/homoglyph domains: " + "; ".join(feat["url_lookalikes"][:3]))
    if feat["sender_name_domain_mismatch"]:
        lines.append(f"- Sender display name claims '{feat['sender_brand_claimed']}' "
                     f"but domain is {feat['sender_domain'] or 'unknown'}")
    if feat["sender_freemail"]:
        lines.append("- Sender uses a free webmail domain")
    if feat["sender_auto_localpart"]:
        lines.append("- Sender local-part looks auto-generated / reference-number style")
    se_hits = [n[3:] for n in SE_RISK if feat.get(n, 0) > 0]
    if se_hits:
        lines.append("- Social-engineering cues: "
                     + ", ".join(f"{n}({feat['se_' + n]})" for n in se_hits))
    lines.append(f"- Layer-1 risk score: {score} ({band})")

    return {
        "layer1_risk_score": score,
        "layer1_risk_band": band,
        "layer1_flags": triggered,
        "layer1_summary": "\n".join(lines),
    }


def analyze_row(row: pd.Series) -> dict:
    subject = str(row.get("subject", "") or "")
    sender = str(row.get("sender", "") or "")
    body = str(row.get("body", "") or "")
    stored = row.get("urls")
    if hasattr(stored, "tolist"):
        stored = stored.tolist()
    elif not isinstance(stored, list):
        stored = []

    feat = {}
    feat.update(analyze_urls(f"{subject}\n{body}", stored))
    feat.update(analyze_sender(sender))
    feat.update(analyze_social(subject, body))
    feat.update(score_and_summarize(feat))
    return feat


def build_augmented_input(row: pd.Series, summary: str,
                          limit_chars: int = 3500) -> str:
    """B2: Layer-1 signals + original email, in the same shape Layer 2 expects
    (cf. W14 phase_d build_user_prompt)."""
    subject = str(row.get("subject", "") or "")[:300]
    sender = str(row.get("sender", "") or "")[:200]
    body = str(row.get("body", "") or "")[:limit_chars]
    return f"{summary}\n\n[EMAIL]\nSubject: {subject}\nSender: {sender}\n\n{body}"


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #

def feature_stats(df: pd.DataFrame) -> tuple[str, dict]:
    """Per-class prevalence of each boolean flag + mean risk score."""
    classes = [c for c in ("phishing", "benign") if c in set(df["label"])]
    stats: dict = {"n_by_class": {}, "flags": {}, "mean_risk": {}}
    for c in classes:
        stats["n_by_class"][c] = int((df["label"] == c).sum())

    rows_md = ["| Signal | " + " | ".join(f"{c} (%)" for c in classes) + " |",
               "|---" * (len(classes) + 1) + "|"]
    for flag in BOOL_FLAGS:
        cells = []
        stats["flags"][flag] = {}
        for c in classes:
            sub = df[df["label"] == c]
            pct = 100.0 * sub[flag].mean() if len(sub) else 0.0
            stats["flags"][flag][c] = round(pct, 1)
            cells.append(f"{pct:.1f}")
        rows_md.append(f"| {flag} | " + " | ".join(cells) + " |")

    risk_cells = []
    for c in classes:
        sub = df[df["label"] == c]
        m = float(sub["layer1_risk_score"].mean()) if len(sub) else 0.0
        stats["mean_risk"][c] = round(m, 2)
        risk_cells.append(f"{m:.2f}")
    rows_md.append(f"| **mean risk score** | " + " | ".join(risk_cells) + " |")

    return "\n".join(rows_md), stats


def threshold_sweep(df: pd.DataFrame) -> str:
    """Layer-1-only risk-score baseline: treat score >= t as 'phishing' and
    report precision/recall/F1 against the true label. This is the deterministic
    'keyword/rule baseline' row for the W15 method-comparison matrix."""
    if "phishing" not in set(df["label"]):
        return "_(no phishing label present; sweep skipped)_"
    y = (df["label"] == "phishing").astype(int)
    lines = ["| threshold | precision | recall | F1 | flagged |",
             "|---:|---:|---:|---:|---:|"]
    for t in range(1, 11):
        pred = (df["layer1_risk_score"] >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        lines.append(f"| {t} | {prec:.3f} | {rec:.3f} | {f1:.3f} | {tp + fp} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    here = Path(__file__).resolve()
    # default: ./data/preprocessed.parquet next to this script (server layout)
    default_input = here.parent / "data" / "preprocessed.parquet"

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(default_input),
                    help="preprocessed.parquet (default: %(default)s)")
    ap.add_argument("--out", default=str(here.parent / "outputs"),
                    help="output directory (default: %(default)s)")
    ap.add_argument("--limit-chars", type=int, default=3500,
                    help="body truncation for augmented_input (matches W14 phase_d)")
    ap.add_argument("--sample", type=int, default=0,
                    help="if >0, process only the first N rows (smoke test)")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] reading {in_path} ...")
    df = pd.read_parquet(in_path)
    if args.sample > 0:
        df = df.head(args.sample).copy()
    print(f"  {len(df):,} rows, columns: {list(df.columns)}")

    print("[2/4] extracting Layer-1 features ...")
    feats = df.apply(analyze_row, axis=1, result_type="expand")
    df = pd.concat([df.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)

    print("[3/4] building augmented_input (B2) ...")
    df["augmented_input"] = [
        build_augmented_input(df.iloc[i], df.iloc[i]["layer1_summary"], args.limit_chars)
        for i in range(len(df))
    ]
    # list columns -> JSON strings so parquet round-trips cleanly everywhere
    for col in ("layer1_flags", "url_lookalikes"):
        df[col] = df[col].apply(lambda v: json.dumps(v, ensure_ascii=False))

    parquet_path = out_dir / "prefiltered.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"  wrote {parquet_path}  ({len(df):,} rows, {df.shape[1]} columns)")

    print("[4/4] writing feature stats + threshold sweep ...")
    stats_md, stats = feature_stats(df)
    sweep_md = threshold_sweep(df)
    (out_dir / "layer1_feature_stats.md").write_text(
        "# Layer 1 feature prevalence (phishing vs benign)\n\n"
        + stats_md + "\n", encoding="utf-8")
    (out_dir / "layer1_feature_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "layer1_threshold_sweep.md").write_text(
        "# Layer-1-only risk-score baseline (deterministic)\n\n"
        + sweep_md + "\n", encoding="utf-8")

    print()
    print(stats_md)
    print()
    print(sweep_md)
    print()
    print(f"  wrote {out_dir / 'layer1_feature_stats.md'}")
    print(f"  wrote {out_dir / 'layer1_feature_stats.json'}")
    print(f"  wrote {out_dir / 'layer1_threshold_sweep.md'}")


if __name__ == "__main__":
    main()
