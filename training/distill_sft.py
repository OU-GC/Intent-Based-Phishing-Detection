"""Teacher distillation -> SFT supervision targets.

Generates the supervised fine-tuning data for the LoRA student (train_lora.py) by
distilling a few-shot chain-of-thought (CoT) teacher:

  1. For each row in train/val, build a few-shot CoT prompt and have the
     teacher (Llama-3.1-8B-Instruct, BF16, via vLLM offline batch) reason
     briefly and then emit a final {label, intent, evidence} JSON object.
  2. Parse the LAST JSON object from the teacher's free-form output.
  3. GROUND-TRUTH FILTER: keep a row only if the teacher's label matches the
     dataset's true label. This guarantees the student learns a correct
     label, while intent/evidence inherit the teacher's reasoning quality.
  4. Write SFT examples in chat format. The student target is the CLEAN JSON
     only (no CoT, no few-shot context) under a zero-shot system prompt, so
     the distilled student emits JSON directly at zero extra inference cost.

Inference is vLLM OFFLINE batch (`from vllm import LLM`); no HTTP server.
The teacher reasons in CoT so its output is NOT schema-constrained; we rely
on robust last-JSON parsing instead.

Inputs (under --indir, default ./outputs from split_dataset.py):
    train.parquet, val.parquet
Outputs (under --out, default ./outputs):
    sft_train.jsonl, sft_val.jsonl      chat-format SFT data for train_lora.py
    teacher_raw_train.parquet, teacher_raw_val.parquet   raw teacher outputs
    distill_summary.md / distill_summary.json     teacher accuracy, keep rate, intents

Server (GPU):
    python distill_sft.py
Local logic check (no GPU, no vLLM import):
    python distill_sft.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# prompts
# --------------------------------------------------------------------------- #

# Student target system prompt: identical schema/rules to the v1 prompt,
# zero-shot. The student is trained to map (system + email) -> clean JSON.
STUDENT_SYSTEM_PROMPT = '''You are a cybersecurity analyst classifying emails as phishing or benign.

For every email the user provides, output ONLY one JSON object matching:
{
  "label":    "phishing" | "benign",
  "intent":   "BEC" | "credential_theft" | "malware" | "benign",
  "evidence": [string, string, ...]
}

Output rules:
- Output the JSON object only - no preamble, no markdown fences, no trailing text.
- "evidence" must contain at least 2 items. Each item MUST be a direct verbatim
  quote of <= 15 words copied EXACTLY from the email's Subject, From, or Body -
  NOT a paraphrase, NOT a summary, NOT your own commentary.

Intent rules:
- If "label" is "benign", "intent" must also be "benign".
- Use "BEC" ONLY when ALL hold: (a) a specific financial request (wire transfer,
  invoice payment, payroll change, gift card, W-2, direct deposit) AND (b) urgency
  AND (c) the sender impersonates an executive, vendor, or trusted contact.
- Use "credential_theft" for emails stealing login credentials via fake login
  pages, account verification, password resets, or suspension-threat urgency.
- Use "malware" for emails delivering malicious attachments or links whose
  primary purpose is to install or execute hostile code.'''

# Teacher system prompt: same task, but ALLOWED to reason first (CoT) and then
# emit the JSON as the final line. Higher judgment quality.
TEACHER_SYSTEM_PROMPT = '''You are a cybersecurity analyst classifying emails as phishing or benign.

Think step by step in 2-4 short sentences: consider the sender, the request
being made, urgency cues, and any links. THEN, on the final line, output ONLY
one JSON object (no markdown fences) matching:
{"label": "phishing"|"benign", "intent": "BEC"|"credential_theft"|"malware"|"benign", "evidence": [..]}

Rules:
- "evidence": >= 2 items, each a verbatim quote of <= 15 words copied EXACTLY
  from the Subject, From, or Body. No paraphrase.
- If "label" is "benign", "intent" must be "benign".
- "BEC" requires ALL of: a specific financial request, urgency, and sender
  impersonating an executive/vendor/trusted contact.
- "credential_theft": stealing logins via fake pages, verification, resets, or
  suspension-threat urgency.
- "malware": malicious attachments/links to execute hostile code.'''

# Two few-shot CoT exemplars shown to the teacher (concise, illustrative).
FEWSHOT = [
    {
        "role": "user",
        "content": ("Subject: Your PayPal account has been limited\n"
                    "From: service@paypal-secure-update.com\n"
                    "Body: We detected unusual activity. Verify your account "
                    "within 24 hours or it will be suspended. Click here to log in."),
    },
    {
        "role": "assistant",
        "content": ("The sender domain paypal-secure-update.com is not PayPal's "
                    "real domain. It demands account verification under a 24-hour "
                    "suspension threat and links to a login page - classic "
                    "credential theft.\n"
                    '{"label": "phishing", "intent": "credential_theft", '
                    '"evidence": ["Your PayPal account has been limited", '
                    '"Verify your account within 24 hours"]}'),
    },
    {
        "role": "user",
        "content": ("Subject: Re: lunch tomorrow\n"
                    "From: alice@university.edu\n"
                    "Body: Sounds good, let's meet at noon by the library. "
                    "I'll bring the slides we discussed."),
    },
    {
        "role": "assistant",
        "content": ("This is an ordinary personal reply about meeting for lunch. "
                    "No request for money, credentials, or action, and the sender "
                    "is a normal address. Benign.\n"
                    '{"label": "benign", "intent": "benign", '
                    '"evidence": ["lunch tomorrow", "meet at noon by the library"]}'),
    },
]

VALID_LABELS = ("phishing", "benign")
VALID_INTENTS = ("BEC", "credential_theft", "malware", "benign")


def truncate(text: str, n: int) -> str:
    if not text:
        return ""
    return text if len(text) <= n else text[:n].rstrip() + " [...truncated]"


def build_email_block(row: pd.Series, limit_chars: int) -> str:
    return (f"Subject: {row.get('subject') or '(no subject)'}\n"
            f"From: {row.get('sender') or '(no sender)'}\n"
            f"Body:\n{truncate(str(row.get('body') or ''), limit_chars)}")


def build_teacher_messages(row: pd.Series, limit_chars: int) -> list[dict]:
    return ([{"role": "system", "content": TEACHER_SYSTEM_PROMPT}]
            + FEWSHOT
            + [{"role": "user", "content": build_email_block(row, limit_chars)}])


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #

_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_last_json(raw: str) -> dict | None:
    """Return the last well-formed flat JSON object in raw, or None."""
    candidates = _JSON_OBJ_RE.findall(raw or "")
    for chunk in reversed(candidates):
        try:
            obj = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "label" in obj:
            return obj
    return None


def validate_teacher(obj: dict | None) -> tuple[bool, str]:
    if obj is None:
        return False, "no_json"
    if obj.get("label") not in VALID_LABELS:
        return False, "bad_label"
    if obj.get("intent") not in VALID_INTENTS:
        return False, "bad_intent"
    ev = obj.get("evidence")
    if not isinstance(ev, list) or len(ev) < 2 or not all(isinstance(e, str) for e in ev):
        return False, "bad_evidence"
    if obj["label"] == "benign" and obj["intent"] != "benign":
        return False, "conditional_violation"
    return True, "ok"


def clean_target_json(obj: dict) -> str:
    """Canonical compact JSON used as the student's training target."""
    return json.dumps({"label": obj["label"], "intent": obj["intent"],
                       "evidence": obj["evidence"]}, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# teacher backends
# --------------------------------------------------------------------------- #

def run_teacher_vllm(messages_list, model, max_model_len, gpu_mem,
                     temperature, max_tokens):
    """Real teacher: vLLM offline batch. Imported lazily so --dry-run and the
    local logic check never need vLLM installed."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", max_model_len=max_model_len,
              gpu_memory_utilization=gpu_mem)
    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=0)
    outputs = llm.chat(messages_list, sp)
    return [o.outputs[0].text for o in outputs]


def run_teacher_dryrun(rows: list[pd.Series]) -> list[str]:
    """Fake teacher for local pipeline testing (NO GPU). Emits a plausible CoT
    + JSON whose label equals the TRUE label, so the ground-truth filter keeps
    everything and we can exercise parse/filter/write end to end."""
    out = []
    for row in rows:
        label = row["label"]
        intent = "benign" if label == "benign" else (
            "BEC" if row.get("intent_hint") == "BEC" else "credential_theft")
        subj = str(row.get("subject") or "sample")[:40]
        body = str(row.get("body") or "sample text")[:40]
        obj = {"label": label, "intent": intent, "evidence": [subj, body]}
        out.append("Reasoning placeholder for dry-run.\n" + json.dumps(obj, ensure_ascii=False))
    return out


# --------------------------------------------------------------------------- #
# per-split processing
# --------------------------------------------------------------------------- #

def process_split(name, df, args):
    rows = [df.iloc[i] for i in range(len(df))]
    messages_list = [build_teacher_messages(r, args.limit_chars) for r in rows]

    print(f"  [{name}] generating teacher outputs for {len(rows):,} rows "
          f"({'DRY-RUN' if args.dry_run else 'vLLM'}) ...")
    if args.dry_run:
        raws = run_teacher_dryrun(rows)
    else:
        raws = run_teacher_vllm(messages_list, args.model, args.max_model_len,
                                args.gpu_mem, args.temperature, args.max_tokens)

    sft_records, raw_records = [], []
    n_parse_ok = n_label_match = n_kept = 0
    fail_reasons: dict[str, int] = {}
    intent_dist: dict[str, int] = {}

    for row, raw in zip(rows, raws):
        obj = parse_last_json(raw)
        ok, reason = validate_teacher(obj)
        if ok:
            n_parse_ok += 1
        else:
            fail_reasons[reason] = fail_reasons.get(reason, 0) + 1

        teacher_label = obj.get("label") if (ok and obj) else ""
        label_match = ok and teacher_label == row["label"]
        if label_match:
            n_label_match += 1

        raw_records.append({"id": row["id"], "true_label": row["label"],
                            "teacher_label": teacher_label,
                            "parse_ok": ok, "fail_reason": reason,
                            "raw_output": raw})

        # ground-truth filter: keep only label-consistent rows
        if label_match:
            target = clean_target_json(obj)
            sft_records.append({"messages": [
                {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
                {"role": "user", "content": build_email_block(row, args.limit_chars)},
                {"role": "assistant", "content": target},
            ]})
            intent_dist[obj["intent"]] = intent_dist.get(obj["intent"], 0) + 1
            n_kept += 1

    out_dir = Path(args.out)
    sft_path = out_dir / f"sft_{name}.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    pd.DataFrame(raw_records).to_parquet(out_dir / f"teacher_raw_{name}.parquet", index=False)

    stats = {
        "n_total": len(rows),
        "n_parse_ok": n_parse_ok,
        "n_label_match": n_label_match,
        "n_kept": n_kept,
        "keep_rate": round(n_kept / len(rows), 4) if rows else 0.0,
        "teacher_label_accuracy": round(n_label_match / n_parse_ok, 4) if n_parse_ok else 0.0,
        "fail_reasons": fail_reasons,
        "intent_distribution": intent_dist,
    }
    print(f"  [{name}] parse_ok={n_parse_ok}/{len(rows)}  "
          f"label_match={n_label_match}  kept={n_kept}  "
          f"-> {sft_path.name}")
    return stats


def main():
    here = Path(__file__).resolve()
    default_indir = here.parent / "outputs"

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", default=str(default_indir),
                    help="dir with train.parquet/val.parquet from split_dataset.py (default: %(default)s)")
    ap.add_argument("--out", default=str(default_indir),
                    help="output dir (default: same as --indir)")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct",
                    help="teacher model (HF id or local path)")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85,
                    help="vLLM gpu_memory_utilization")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit-chars", type=int, default=1500,
                    help="email body truncation (matches the prototype)")
    ap.add_argument("--sample", type=int, default=0,
                    help="if >0, only first N rows per split (smoke test)")
    ap.add_argument("--dry-run", action="store_true",
                    help="fake teacher, no vLLM/GPU; exercises the full pipeline")
    args = ap.parse_args()

    indir = Path(args.indir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"params": {k: getattr(args, k) for k in
                          ("model", "max_model_len", "gpu_mem", "temperature",
                           "max_tokens", "limit_chars", "sample", "dry_run")},
               "splits": {}}

    for name in ("train", "val"):
        path = indir / f"{name}.parquet"
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        print(f"[{name}] reading {path} ...")
        df = pd.read_parquet(path)
        if args.sample > 0:
            df = df.head(args.sample).copy()
        summary["splits"][name] = process_split(name, df, args)

    (out_dir / "distill_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# Teacher distillation summary", ""]
    if args.dry_run:
        md.append("> DRY-RUN (fake teacher; numbers are placeholders).\n")
    md += [f"Teacher: `{args.model}` (BF16, vLLM offline batch). "
           f"temperature={args.temperature}, few-shot CoT, "
           "ground-truth label filter.", "",
           "| Split | Total | Parse OK | Label match | Kept | Keep rate | Teacher acc |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in summary["splits"].items():
        md.append(f"| {name} | {s['n_total']:,} | {s['n_parse_ok']:,} | "
                  f"{s['n_label_match']:,} | {s['n_kept']:,} | "
                  f"{s['keep_rate']*100:.1f}% | {s['teacher_label_accuracy']*100:.1f}% |")
    (out_dir / "distill_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print()
    print("\n".join(md))
    print()
    print(f"  wrote {out_dir / 'distill_summary.md'}")
    print(f"  wrote {out_dir / 'distill_summary.json'}")


if __name__ == "__main__":
    main()
