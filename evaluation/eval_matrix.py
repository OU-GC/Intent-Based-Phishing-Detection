"""Four-method robustness evaluation matrix.

Runs four detection methods over five test sets (clean + four evasions) and
computes the performance + robustness-gap matrix that is the core result of
the project. All inference uses transformers + generate (same stack as the
LoRA training and paraphrase steps); JSON is
extracted with a robust parser (json.loads -> regex fallback -> "unknown"),
no schema-constrained decoding.

The four methods, evaluated on the SAME held-out test sets:

  zero_shot   base model + zero-shot student system prompt
  fewshot_cot base model + the few-shot chain-of-thought teacher prompt reused
              from the distillation step
  lora        base model + LoRA adapter (the fine-tuned student) + zero-shot prompt
  main        lora + Hybrid Layer 1: the deterministic pre-filter summary
              (from prefilter/prefilter.py) is prepended to the email, exactly as
              the augmented_input used to train the student

The base model is loaded once; the LoRA adapter is attached/detached with PEFT
so the 14.9 GB backbone is not reloaded per method.

Test sets (built by perturb_cpu.py, perturb_paraphrase.py, and find_bayesian_poison.py, under --testdir):
    testset_clean.parquet, testset_typo.parquet, testset_urlobf.parquet,
    testset_paraphrase.parquet, testset_bayesian.parquet

Outputs (under --out, default ./outputs):
    predictions_<method>_<testset>.parquet   per-row predictions (audit)
    metrics.json                          full metrics, every method x testset
    matrix_f1.md                          F1 matrix + robustness gap table
    matrix_full.md                        accuracy/precision/recall/F1 tables

Server (GPU):
    python eval_matrix.py
Local logic check (no GPU/model; uses a stub generator):
    python eval_matrix.py --dry-run --sample 8
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

# reuse the Layer 1 pre-filter from the prefilter module for the main-system condition
PREFILTER_DIR = Path(__file__).resolve().parents[1] / "prefilter"
sys.path.insert(0, str(PREFILTER_DIR))

TESTSETS = ["clean", "typo", "urlobf", "paraphrase", "bayesian"]
METHODS = ["zero_shot", "fewshot_cot", "lora", "main"]

# ---- zero-shot student system prompt (matches the distill_sft.py STUDENT_SYSTEM_PROMPT) ----
STUDENT_SYSTEM_PROMPT = '''You are a cybersecurity analyst classifying emails as phishing or benign.

For every email the user provides, output ONLY one JSON object matching:
{
  "label":    "phishing" | "benign",
  "intent":   "BEC" | "credential_theft" | "malware" | "benign",
  "evidence": [string, string, ...]
}

Output rules:
- Output the JSON object only - no preamble, no markdown fences, no trailing text.
- "evidence" must contain at least 2 items, each a verbatim quote of <= 15 words
  copied EXACTLY from the email's Subject, From, or Body.

Intent rules:
- If "label" is "benign", "intent" must also be "benign".
- Use "BEC" only for a specific financial request framed as urgent from someone
  impersonating an executive, vendor, or trusted contact.
- Use "credential_theft" for stealing logins via fake pages, verification,
  resets, or suspension-threat urgency.
- Use "malware" for malicious attachments or links to execute hostile code.'''

# ---- few-shot CoT teacher prompt (matches the distill_sft.py TEACHER_SYSTEM_PROMPT + FEWSHOT) ----
TEACHER_SYSTEM_PROMPT = '''You are a cybersecurity analyst classifying emails as phishing or benign.

Think step by step in 2-4 short sentences: consider the sender, the request
being made, urgency cues, and any links. THEN, on the final line, output ONLY
one JSON object (no markdown fences) matching:
{"label": "phishing"|"benign", "intent": "BEC"|"credential_theft"|"malware"|"benign", "evidence": [..]}

Rules:
- "evidence": >= 2 items, each a verbatim quote of <= 15 words from Subject, From, or Body.
- If "label" is "benign", "intent" must be "benign".
- "BEC": specific financial request + urgency + impersonation of exec/vendor/contact.
- "credential_theft": fake pages, verification, resets, suspension-threat urgency.
- "malware": malicious attachments/links to execute hostile code.'''

FEWSHOT = [
    {"role": "user", "content": ("Subject: Your PayPal account has been limited\n"
        "From: service@paypal-secure-update.com\n"
        "Body: We detected unusual activity. Verify your account within 24 hours "
        "or it will be suspended. Click here to log in.")},
    {"role": "assistant", "content": ("The sender domain paypal-secure-update.com is "
        "not PayPal's real domain. It demands account verification under a 24-hour "
        "suspension threat and links to a login page - classic credential theft.\n"
        '{"label": "phishing", "intent": "credential_theft", "evidence": '
        '["Your PayPal account has been limited", "Verify your account within 24 hours"]}')},
    {"role": "user", "content": ("Subject: Re: lunch tomorrow\n"
        "From: alice@university.edu\n"
        "Body: Sounds good, let's meet at noon by the library. I'll bring the slides.")},
    {"role": "assistant", "content": ("This is an ordinary personal reply about lunch. "
        "No request for money, credentials, or action, and the sender is normal. Benign.\n"
        '{"label": "benign", "intent": "benign", "evidence": '
        '["lunch tomorrow", "meet at noon by the library"]}')},
]


def truncate(text: str, n: int) -> str:
    if not text:
        return ""
    return text if len(text) <= n else text[:n].rstrip()


def email_block(row, limit_chars: int) -> str:
    return (f"Subject: {row.get('subject') or '(no subject)'}\n"
            f"From: {row.get('sender') or '(no sender)'}\n"
            f"Body:\n{truncate(str(row.get('body') or ''), limit_chars)}")


def build_messages(row, method: str, limit_chars: int):
    """Return the chat messages for one email under a given method."""
    if method == "fewshot_cot":
        body = email_block(row, limit_chars)
        return [{"role": "system", "content": TEACHER_SYSTEM_PROMPT}, *FEWSHOT,
                {"role": "user", "content": body}]
    # zero_shot, lora, main all use the student system prompt
    if method == "main":
        # prepend Layer 1 deterministic summary, mirroring augmented_input
        from prefilter import analyze_row  # noqa: E402
        feat = analyze_row(row)
        user = f"{feat['layer1_summary']}\n\n[EMAIL]\n{email_block(row, limit_chars)}"
    else:
        user = email_block(row, limit_chars)
    return [{"role": "system", "content": STUDENT_SYSTEM_PROMPT},
            {"role": "user", "content": user}]


# --------------------------------------------------------------------------- #
# robust parser (two-layer)
# --------------------------------------------------------------------------- #

def parse_label(raw: str) -> str:
    """Extract label from model output: json.loads -> regex -> 'unknown'."""
    if not raw:
        return "unknown"
    # try last JSON object
    for chunk in reversed(re.findall(r"\{[^{}]*\}", raw, re.DOTALL)):
        try:
            obj = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("label") in ("phishing", "benign"):
            return obj["label"]
    # regex fallback on a "label": "..." pattern
    m = re.search(r'"label"\s*:\s*"(phishing|benign)"', raw)
    if m:
        return m.group(1)
    # last-ditch keyword heuristic
    low = raw.lower()
    if "phishing" in low and "benign" not in low:
        return "phishing"
    if "benign" in low and "phishing" not in low:
        return "benign"
    return "unknown"


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #

def compute_metrics(y_true, y_pred) -> dict:
    """Binary metrics with phishing as the positive class. Unknown predictions
    count as wrong (and as not-phishing for precision/recall)."""
    tp = fp = tn = fn = unknown = 0
    for t, p in zip(y_true, y_pred):
        if p == "unknown":
            unknown += 1
        pos_pred = p == "phishing"
        pos_true = t == "phishing"
        if pos_true and pos_pred:
            tp += 1
        elif pos_true and not pos_pred:
            fn += 1
        elif not pos_true and pos_pred:
            fp += 1
        else:
            tn += 1
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"accuracy": round(acc, 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "unknown": unknown, "n": n}


# --------------------------------------------------------------------------- #
# generation backends
# --------------------------------------------------------------------------- #

class HFRunner:
    """Loads base model once; attaches/detaches LoRA per method."""

    def __init__(self, model_id, adapter_dir, max_new_tokens):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.adapter_dir = adapter_dir
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map="cuda")
        self.model.eval()
        self._lora_loaded = False

    def set_lora(self, enabled: bool):
        from peft import PeftModel
        if enabled and not self._lora_loaded:
            self.model = PeftModel.from_pretrained(self.model, self.adapter_dir)
            self.model.eval()
            self._lora_loaded = True
        elif not enabled and self._lora_loaded:
            self.model = self.model.unload()  # back to base
            self._lora_loaded = False

    def generate(self, messages_list, batch_size=8):
        outs = []
        for s in range(0, len(messages_list), batch_size):
            batch = messages_list[s:s + batch_size]
            prompts = [self.tok.apply_chat_template(m, tokenize=False,
                       add_generation_prompt=True) for m in batch]
            enc = self.tok(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=2048).to("cuda")
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                          do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            for i in range(len(batch)):
                new = gen[i][enc["input_ids"].shape[1]:]
                outs.append(self.tok.decode(new, skip_special_tokens=True).strip())
        return outs


class StubRunner:
    """Dry-run generator: emits a JSON guess from the true label so the full
    pipeline (parse -> metrics -> matrix) can be exercised without a GPU."""

    def __init__(self, *_, **__):
        self._labels = None

    def set_lora(self, enabled):
        pass

    def generate(self, messages_list, batch_size=8):
        # crude: guess phishing if the email block mentions a cue word
        outs = []
        for m in messages_list:
            text = m[-1]["content"].lower()
            guess = "phishing" if any(w in text for w in
                     ("verify", "account", "suspend", "click", "urgent", "bank")) else "benign"
            intent = "benign" if guess == "benign" else "credential_theft"
            outs.append(f'{{"label": "{guess}", "intent": "{intent}", '
                        f'"evidence": ["stub one", "stub two"]}}')
        return outs


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    here = Path(__file__).resolve()
    default_dir = here.parent / "outputs"
    default_adapter = here.parents[1] / "training" / "lora_out" / "lora_adapter"

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testdir", default=str(default_dir),
                    help="dir with testset_*.parquet (default: %(default)s)")
    ap.add_argument("--out", default=str(default_dir))
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--adapter", default=str(default_adapter),
                    help="LoRA adapter dir from the training step")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit-chars", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--testsets", nargs="+", default=TESTSETS, choices=TESTSETS)
    ap.add_argument("--sample", type=int, default=0,
                    help="if >0, first N rows per test set (smoke test)")
    ap.add_argument("--dry-run", action="store_true",
                    help="stub generator, no GPU/model")
    args = ap.parse_args()

    testdir = Path(args.testdir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # load requested test sets
    data = {}
    for ts in args.testsets:
        path = testdir / f"testset_{ts}.parquet"
        if not path.exists():
            print(f"  [skip] {path} not found")
            continue
        df = pd.read_parquet(path)
        if args.sample > 0:
            df = pd.concat([df[df.label == "phishing"].head(args.sample),
                            df[df.label == "benign"].head(args.sample)],
                           ignore_index=True)
        data[ts] = df.reset_index(drop=True)
        print(f"  loaded testset_{ts}: {len(data[ts])} rows")

    Runner = StubRunner if args.dry_run else HFRunner
    runner = Runner(args.model, args.adapter, args.max_new_tokens)

    metrics = {m: {} for m in args.methods}
    # order methods so LoRA-using ones are grouped (attach adapter once)
    method_order = [m for m in ("zero_shot", "fewshot_cot", "lora", "main")
                    if m in args.methods]

    for method in method_order:
        runner.set_lora(method in ("lora", "main"))
        for ts, df in data.items():
            msgs = [build_messages(df.iloc[i], method, args.limit_chars)
                    for i in range(len(df))]
            print(f"[run] method={method} testset={ts} ({len(df)} rows) ...")
            raws = runner.generate(msgs, batch_size=args.batch_size)
            preds = [parse_label(r) for r in raws]
            y_true = list(df["label"])
            metrics[method][ts] = compute_metrics(y_true, preds)
            pd.DataFrame({"id": df["id"], "label_true": y_true,
                          "pred": preds, "raw": raws}).to_parquet(
                out_dir / f"predictions_{method}_{ts}.parquet", index=False)

    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")

    # ---- F1 matrix + robustness gap ----
    def f1(m, ts):
        return metrics.get(m, {}).get(ts, {}).get("f1")

    present_ts = [ts for ts in TESTSETS if ts in data]
    lines = ["# Robustness evaluation matrix", "",
             "## F1 by method and test set", "",
             "| Method | " + " | ".join(present_ts) + " |",
             "|---|" + "---|" * len(present_ts)]
    for m in method_order:
        cells = [f"{f1(m, ts):.3f}" if f1(m, ts) is not None else "-"
                 for ts in present_ts]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    if "clean" in data:
        lines += ["", "## Robustness gap (clean F1 - perturbed F1)", "",
                  "| Method | " + " | ".join(t for t in present_ts if t != "clean") + " |",
                  "|---|" + "---|" * (len(present_ts) - 1)]
        for m in method_order:
            base = f1(m, "clean")
            cells = []
            for ts in present_ts:
                if ts == "clean":
                    continue
                v = f1(m, ts)
                cells.append(f"{base - v:+.3f}" if (base is not None and v is not None) else "-")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    (out_dir / "matrix_f1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- full metrics tables ----
    full = ["# Full metrics", ""]
    for ts in present_ts:
        full += [f"## Test set: {ts}", "",
                 "| Method | Acc | Prec | Rec | F1 | unknown |",
                 "|---|---:|---:|---:|---:|---:|"]
        for m in method_order:
            d = metrics.get(m, {}).get(ts)
            if d:
                full.append(f"| {m} | {d['accuracy']:.3f} | {d['precision']:.3f} | "
                            f"{d['recall']:.3f} | {d['f1']:.3f} | {d['unknown']} |")
        full.append("")
    (out_dir / "matrix_full.md").write_text("\n".join(full) + "\n", encoding="utf-8")

    print()
    print("\n".join(lines))
    print()
    print(f"  wrote {out_dir / 'metrics.json'}")
    print(f"  wrote {out_dir / 'matrix_f1.md'}")
    print(f"  wrote {out_dir / 'matrix_full.md'}")


if __name__ == "__main__":
    main()
