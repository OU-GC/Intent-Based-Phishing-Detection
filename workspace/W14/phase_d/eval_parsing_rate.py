"""Phase D — Parsing rate evaluation under two conditions:
    A. prompt-only (Ollama default, no schema enforcement)
    B. prompt + format=<JSON schema> (Ollama 0.5+ schema-constrained sampling)

20 samples (10 phishing + 10 benign, stratified, fixed seed) drawn from Phase A
parquet, excluding the 4 samples already used in Phase C. Each sample is sent
twice (A then B) to the local Ollama API at localhost:11434.

Outputs:
    outputs/responses.csv      one row per (sample, condition)
    outputs/summary.json       aggregated stats
    outputs/summary.md         markdown ready for Section V.D
"""

from __future__ import annotations

import csv
import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
PARQUET = ROOT.parent / "phase_a" / "outputs" / "preprocessed.parquet"
PHASE_C_MANIFEST = ROOT.parent / "phase_c" / "samples_manifest.json"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.1:8b"
SEED = 43
N_PER_CLASS = 10
MAX_BODY_CHARS = 1500
NUM_CTX = 4096
TEMPERATURE = 0.1
NUM_PREDICT = 512

# v1 system prompt (locked Phase C final)
SYSTEM_PROMPT = '''You are a cybersecurity analyst classifying emails as phishing or benign.

For every email the user provides, output ONLY one JSON object matching:
{
  "label":    "phishing" | "benign",
  "intent":   "BEC" | "credential_theft" | "malware" | "benign",
  "evidence": [string, string, ...]
}

Output rules:
- Output the JSON object only — no preamble, no markdown fences, no trailing text.
- "evidence" must contain at least 2 items. Each item MUST be a direct verbatim
  quote of <= 15 words copied EXACTLY from the email's Subject, From, or Body —
  NOT a paraphrase, NOT a summary, NOT your own commentary. If you cannot find
  a verbatim quote that supports your verdict, do not invent one.

Intent rules:
- If "label" is "benign", "intent" must also be "benign".
- Use "BEC" ONLY when ALL of these hold: (a) the email contains a specific
  financial request — wire transfer, invoice payment, payroll change,
  gift card purchase, W-2 disclosure, or direct deposit redirect — AND
  (b) it is framed as urgent AND (c) the sender impersonates an executive,
  vendor, or trusted business contact. Mere mention of an executive's name
  or role is NOT enough; classify by the ACTUAL financial ask.
- Use "credential_theft" for emails that try to steal login credentials via
  fake login pages, account verification prompts, password reset traps, or
  "your account will be suspended" urgency tactics.
- Use "malware" for emails delivering malicious attachments or links whose
  primary purpose is to install or execute hostile code on the recipient.
'''

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["phishing", "benign"]},
        "intent": {"type": "string", "enum": ["BEC", "credential_theft", "malware", "benign"]},
        "evidence": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
        },
    },
    "required": ["label", "intent", "evidence"],
}


def truncate(text: str, n: int = MAX_BODY_CHARS) -> str:
    if text is None:
        return ""
    return text if len(text) <= n else text[:n].rstrip() + " […truncated]"


def build_user_message(row: pd.Series) -> str:
    return (
        f"Subject: {row['subject'] or '(no subject)'}\n"
        f"From: {row['sender'] or '(no sender)'}\n"
        f"Body:\n{truncate(row['body'] or '')}\n"
    )


def call_ollama(user_message: str, use_schema: bool, timeout: int = 120) -> tuple[str, dict]:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "options": {
            "temperature": TEMPERATURE,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
            "seed": SEED,
        },
        "stream": False,
    }
    if use_schema:
        payload["format"] = JSON_SCHEMA
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL, data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["message"]["content"], data


def validate_output(raw: str) -> dict:
    """Return dict of bool flags + parsed payload (or None)."""
    out = {
        "json_ok": False,
        "schema_ok": False,
        "conditional_ok": False,
        "parsed": None,
        "fail_reason": "",
    }
    # try direct parse first
    parsed = None
    try:
        parsed = json.loads(raw.strip())
        out["json_ok"] = True
    except json.JSONDecodeError:
        # try to find JSON object inside (regex fallback)
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group())
                out["json_ok"] = True
                out["fail_reason"] = "needed regex fallback"
            except json.JSONDecodeError as e:
                out["fail_reason"] = f"JSONDecodeError: {e}"
                return out
        else:
            out["fail_reason"] = "no JSON object found"
            return out

    if not isinstance(parsed, dict):
        out["fail_reason"] = "top-level not object"
        return out
    out["parsed"] = parsed

    # schema check
    label = parsed.get("label")
    intent = parsed.get("intent")
    evidence = parsed.get("evidence")
    if label not in ("phishing", "benign"):
        out["fail_reason"] += f" | bad label={label!r}"
        return out
    if intent not in ("BEC", "credential_theft", "malware", "benign"):
        out["fail_reason"] += f" | bad intent={intent!r}"
        return out
    if not isinstance(evidence, list) or len(evidence) < 2:
        out["fail_reason"] += f" | bad evidence={evidence!r}"
        return out
    if not all(isinstance(e, str) for e in evidence):
        out["fail_reason"] += " | evidence items not all strings"
        return out
    out["schema_ok"] = True

    # conditional rule
    if label == "benign" and intent != "benign":
        out["fail_reason"] += " | conditional violation (label=benign, intent!=benign)"
    else:
        out["conditional_ok"] = True
    return out


def pick_samples(df: pd.DataFrame) -> pd.DataFrame:
    phase_c = json.loads(PHASE_C_MANIFEST.read_text(encoding="utf-8"))
    excluded_ids = {row["id"] for row in phase_c}

    phishing_pool = df[(df.label == "phishing") & (~df.id.isin(excluded_ids))
                       & (df.n_tokens.between(100, 600))]
    benign_pool = df[(df.label == "benign") & (~df.id.isin(excluded_ids))
                     & (df.n_tokens.between(60, 400))]

    p_sample = phishing_pool.sample(N_PER_CLASS, random_state=SEED)
    b_sample = benign_pool.sample(N_PER_CLASS, random_state=SEED)
    return pd.concat([p_sample, b_sample]).reset_index(drop=True)


def main():
    print(f"loading {PARQUET}")
    df = pd.read_parquet(PARQUET)
    samples = pick_samples(df)
    print(f"picked {len(samples)} samples ({(samples.label=='phishing').sum()} phishing, "
          f"{(samples.label=='benign').sum()} benign)")

    rows = []
    for i, row in samples.iterrows():
        user_msg = build_user_message(row)
        for condition in ("A_prompt_only", "B_schema_enforced"):
            use_schema = condition == "B_schema_enforced"
            t0 = time.time()
            try:
                raw, meta = call_ollama(user_msg, use_schema=use_schema)
                elapsed = time.time() - t0
                val = validate_output(raw)
                eval_dur_ms = meta.get("eval_duration", 0) / 1e6
                load_dur_ms = meta.get("load_duration", 0) / 1e6
                print(f"  [{i+1:02d}/{len(samples)}] {condition:20s} "
                      f"label_truth={row['label']:8s} "
                      f"json={'Y' if val['json_ok'] else 'N'} "
                      f"schema={'Y' if val['schema_ok'] else 'N'} "
                      f"cond={'Y' if val['conditional_ok'] else 'N'} "
                      f"({elapsed:.1f}s, eval={eval_dur_ms:.0f}ms)")
            except Exception as e:
                print(f"  [{i+1:02d}/{len(samples)}] {condition} ERROR: {type(e).__name__}: {e}")
                raw, val = "", {"json_ok": False, "schema_ok": False,
                                "conditional_ok": False, "parsed": None,
                                "fail_reason": f"API error: {e}"}
                elapsed = time.time() - t0
            rows.append({
                "sample_idx": i + 1,
                "sample_id": row["id"],
                "label_truth": row["label"],
                "condition": condition,
                "json_ok": val["json_ok"],
                "schema_ok": val["schema_ok"],
                "conditional_ok": val["conditional_ok"],
                "fail_reason": val["fail_reason"],
                "model_label": (val["parsed"] or {}).get("label", "") if val["parsed"] else "",
                "model_intent": (val["parsed"] or {}).get("intent", "") if val["parsed"] else "",
                "elapsed_s": round(elapsed, 2),
                "raw_output": raw,
            })

    # write CSV
    csv_path = OUT_DIR / "responses.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {csv_path}")

    # summary
    def rate(cond: str, field: str) -> tuple[int, int, float]:
        sub = [r for r in rows if r["condition"] == cond]
        ok = sum(1 for r in sub if r[field])
        return ok, len(sub), ok / len(sub) if sub else 0.0

    summary = {}
    for cond in ("A_prompt_only", "B_schema_enforced"):
        summary[cond] = {
            "json_parse":  rate(cond, "json_ok"),
            "schema_full": rate(cond, "schema_ok"),
            "conditional": rate(cond, "conditional_ok"),
        }
    # also compute label accuracy (model_label == label_truth) among schema_ok rows
    for cond in summary:
        sub = [r for r in rows if r["condition"] == cond and r["schema_ok"]]
        correct = sum(1 for r in sub if r["model_label"] == r["label_truth"])
        summary[cond]["label_accuracy_among_schema_ok"] = (correct, len(sub),
                                                          correct / len(sub) if sub else 0.0)

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    # markdown summary
    def fmt(t):
        return f"{t[0]}/{t[1]} = {t[2]*100:.1f}%"

    md_lines = [
        "# Phase D — Parsing Rate Evaluation",
        "",
        f"**N = {N_PER_CLASS*2} samples** (stratified: {N_PER_CLASS} phishing + {N_PER_CLASS} benign), "
        f"seed = {SEED}, model = `{MODEL}`, num_ctx = {NUM_CTX}, temperature = {TEMPERATURE}.",
        "",
        "Condition A: prompt-only (no schema enforcement).  ",
        "Condition B: prompt + Ollama `format=<JSON schema>` (llama.cpp GBNF constrained sampling).",
        "",
        "| Metric | A: prompt-only | B: schema-enforced |",
        "|---|---|---|",
        f"| JSON parse OK            | {fmt(summary['A_prompt_only']['json_parse'])}  | {fmt(summary['B_schema_enforced']['json_parse'])}  |",
        f"| Full schema OK           | {fmt(summary['A_prompt_only']['schema_full'])} | {fmt(summary['B_schema_enforced']['schema_full'])} |",
        f"| Conditional rule OK      | {fmt(summary['A_prompt_only']['conditional'])} | {fmt(summary['B_schema_enforced']['conditional'])} |",
        f"| Label accuracy*          | {fmt(summary['A_prompt_only']['label_accuracy_among_schema_ok'])} | {fmt(summary['B_schema_enforced']['label_accuracy_among_schema_ok'])} |",
        "",
        "*Label accuracy computed among schema-OK rows only (rows that produced a parseable label).",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
