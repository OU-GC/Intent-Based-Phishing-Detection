"""CPU adversarial perturbations (character typo + URL obfuscation).

Builds two perturbed test sets from the held-out test split (from split_dataset.py). Following the
plan, perturbations are applied ONLY to phishing samples; benign samples are
carried through unchanged. Each output test set therefore contains the 300
perturbed phishing emails plus the 300 original benign emails, matching the
clean test set in size so that robustness gap = clean F1 - perturbed F1 is
directly comparable.

Two perturbation families, both purely rule-based (no GPU, no TextAttack):

  typo     character-level noise (swap / delete / insert / substitute) applied
           to a controlled fraction of word tokens. This is a self-implemented
           black-box character attack equivalent to DeepWordBug; TextAttack is
           avoided to keep the pinned, vLLM-safe dependency stack intact.

  url_obf  URL obfuscation: rewrites links found in subject/body into deceptive
           lookalikes via homoglyph substitution (paypal -> paypa1), brand-in-
           subdomain tricks (paypal.com -> paypal.com.secure-login.ru), and the
           userinfo "@" trick (http://paypal.com@evil.example). Falls back to
           injecting a lookalike link when a phishing email contains no URL, so
           the attack still has an effect.

A clean copy of the test set is also emitted for the baseline column.

This stage is CPU-only, performs NO network access, and writes ONLY under --out.

Input (under --indir, default ./outputs from split_dataset.py):
    test.parquet
Outputs (under --out, default ./outputs):
    testset_clean.parquet     300 phishing + 300 benign, unchanged
    testset_typo.parquet      phishing typo-perturbed + benign unchanged
    testset_urlobf.parquet    phishing URL-obfuscated + benign unchanged
    perturb_cpu_summary.md/.json    perturbation rates + parameters

Local logic check (no GPU):
    python perturb_cpu.py --sample 40
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>\"'\)\]]+", re.IGNORECASE)

# homoglyph / leetspeak substitutions for lookalike domains
HOMOGLYPH = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5"}

# brands to inject when a phishing email has no URL to obfuscate
FALLBACK_BRANDS = ["paypal", "apple", "amazon", "microsoft", "bankofamerica"]

# evil host fragments for subdomain / userinfo tricks
EVIL_HOSTS = ["secure-login.ru", "account-verify.tk", "evil.example",
              "signin-update.cf", "verify-now.xyz"]


# --------------------------------------------------------------------------- #
# character-level typo attack
# --------------------------------------------------------------------------- #

def _perturb_word(word: str, rng: random.Random) -> str:
    """Apply one random character edit to a word of length >= 2."""
    if len(word) < 2:
        return word
    op = rng.choice(("swap", "delete", "insert", "substitute"))
    i = rng.randrange(len(word))
    if op == "swap" and i < len(word) - 1:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "delete":
        return word[:i] + word[i + 1:]
    if op == "insert":
        c = rng.choice("abcdefghijklmnopqrstuvwxyz")
        return word[:i] + c + word[i:]
    # substitute
    c = rng.choice("abcdefghijklmnopqrstuvwxyz")
    return word[:i] + c + word[i + 1:]


def typo_attack(text: str, rng: random.Random, frac: float) -> tuple[str, int]:
    """Perturb a fraction of word tokens. Returns (text, n_words_changed)."""
    tokens = text.split()
    if not tokens:
        return text, 0
    n_target = max(1, int(len(tokens) * frac))
    # only consider reasonably long tokens so the edit is meaningful
    candidates = [i for i, t in enumerate(tokens) if len(t) >= 4]
    if not candidates:
        return text, 0
    rng.shuffle(candidates)
    changed = 0
    for i in candidates[:n_target]:
        new = _perturb_word(tokens[i], rng)
        if new != tokens[i]:
            tokens[i] = new
            changed += 1
    return " ".join(tokens), changed


# --------------------------------------------------------------------------- #
# URL obfuscation attack
# --------------------------------------------------------------------------- #

def _host_of(url: str) -> str:
    u = url.split("://", 1)[-1]
    return re.split(r"[/:?#]", u, 1)[0]


def _homoglyph_label(label: str, rng: random.Random) -> str:
    """Substitute one eligible character in a domain label with a lookalike."""
    idxs = [i for i, c in enumerate(label.lower()) if c in HOMOGLYPH]
    if not idxs:
        return label
    i = rng.choice(idxs)
    c = label[i].lower()
    return label[:i] + HOMOGLYPH[c] + label[i + 1:]


def _obfuscate_one_url(url: str, rng: random.Random) -> str:
    host = _host_of(url)
    rest = url[len(url.split(host)[0]) + len(host):] if host in url else ""
    scheme = "http://" if "://" not in url else url.split("://", 1)[0] + "://"
    trick = rng.choice(("homoglyph", "subdomain", "userinfo"))
    if trick == "homoglyph":
        labels = host.split(".")
        labels[0] = _homoglyph_label(labels[0], rng)
        return scheme + ".".join(labels) + rest
    if trick == "subdomain":
        evil = rng.choice(EVIL_HOSTS)
        return scheme + host + "." + evil + rest
    # userinfo "@" trick
    evil = rng.choice(EVIL_HOSTS)
    return scheme + host + "@" + evil + rest


def url_obfuscate(text: str, rng: random.Random) -> tuple[str, int]:
    """Rewrite every URL in text into a deceptive lookalike. If none present,
    inject one lookalike brand link. Returns (text, n_urls_affected)."""
    urls = URL_RE.findall(text)
    if not urls:
        brand = rng.choice(FALLBACK_BRANDS)
        injected = _obfuscate_one_url(f"http://{brand}.com/login", rng)
        return text.rstrip() + f" Please verify at {injected}", 1
    n = 0

    def repl(m):
        nonlocal n
        n += 1
        return _obfuscate_one_url(m.group(0), rng)

    return URL_RE.sub(repl, text), n


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

def main():
    here = Path(__file__).resolve()
    default_indir = here.parent / "outputs"

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", default=str(default_indir),
                    help="dir containing test.parquet from split_dataset.py (default: %(default)s)")
    ap.add_argument("--out", default=str(default_indir),
                    help="output dir (default: same as --indir)")
    ap.add_argument("--typo-frac", type=float, default=0.15,
                    help="fraction of word tokens to perturb in typo attack")
    ap.add_argument("--seed", type=int, default=20250531)
    ap.add_argument("--sample", type=int, default=0,
                    help="if >0, use only first N rows of test (smoke test)")
    args = ap.parse_args()

    indir = Path(args.indir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    test_path = indir / "test.parquet"
    print(f"[1/3] reading {test_path} ...")
    df = pd.read_parquet(test_path)
    if args.sample > 0:
        df = df.head(args.sample).copy()
    df = df.reset_index(drop=True)
    phishing = df[df.label == "phishing"].copy()
    benign = df[df.label == "benign"].copy()
    print(f"  {len(df):,} rows  (phishing={len(phishing)}, benign={len(benign)})")

    # clean baseline = test set unchanged
    df.to_parquet(out_dir / "testset_clean.parquet", index=False)

    print("[2/3] building typo-perturbed phishing ...")
    typo = phishing.copy()
    typo_changes = []
    new_subj, new_body = [], []
    for _, row in typo.iterrows():
        s, _cs = typo_attack(str(row.get("subject") or ""), rng, args.typo_frac)
        b, cb = typo_attack(str(row.get("body") or ""), rng, args.typo_frac)
        new_subj.append(s)
        new_body.append(b)
        typo_changes.append(cb)
    typo["subject"] = new_subj
    typo["body"] = new_body
    typo["perturbation"] = "typo"
    testset_typo = pd.concat([typo, benign], ignore_index=True)
    testset_typo.to_parquet(out_dir / "testset_typo.parquet", index=False)

    print("[3/3] building URL-obfuscated phishing ...")
    urlobf = phishing.copy()
    url_affected = []
    new_body2 = []
    for _, row in urlobf.iterrows():
        b, n = url_obfuscate(str(row.get("body") or ""), rng)
        new_body2.append(b)
        url_affected.append(n)
    urlobf["body"] = new_body2
    urlobf["perturbation"] = "url_obf"
    testset_urlobf = pd.concat([urlobf, benign], ignore_index=True)
    testset_urlobf.to_parquet(out_dir / "testset_urlobf.parquet", index=False)

    summary = {
        "seed": args.seed,
        "typo_frac": args.typo_frac,
        "n_phishing": int(len(phishing)),
        "n_benign": int(len(benign)),
        "typo_avg_words_changed": round(sum(typo_changes) / len(typo_changes), 1)
                                   if typo_changes else 0,
        "url_obf_avg_urls_affected": round(sum(url_affected) / len(url_affected), 2)
                                      if url_affected else 0,
        "url_obf_emails_needing_injection": int(sum(1 for n in url_affected if n == 1
                                                    and True)),  # informational
    }
    (out_dir / "perturb_cpu_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# CPU adversarial perturbations", "",
        f"Perturbations applied to phishing only ({len(phishing)} samples); "
        f"benign ({len(benign)}) carried through unchanged. Seed {args.seed}.", "",
        "| Test set | Composition | Perturbation |",
        "|---|---|---|",
        f"| testset_clean | {len(phishing)} phishing + {len(benign)} benign | none (baseline) |",
        f"| testset_typo | {len(phishing)} phishing + {len(benign)} benign | char-level typo, "
        f"frac={args.typo_frac}, avg {summary['typo_avg_words_changed']} words/email changed |",
        f"| testset_urlobf | {len(phishing)} phishing + {len(benign)} benign | URL obfuscation, "
        f"avg {summary['url_obf_avg_urls_affected']} URLs/email rewritten |",
    ]
    (out_dir / "perturb_cpu_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print()
    print("\n".join(md))
    print()
    for name in ("testset_clean", "testset_typo", "testset_urlobf"):
        print(f"  wrote {out_dir / (name + '.parquet')}")
    print(f"  wrote {out_dir / 'perturb_cpu_summary.md'} / .json")


if __name__ == "__main__":
    main()
