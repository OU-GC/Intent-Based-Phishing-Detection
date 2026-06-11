"""W15 Phase D1b - LLM paraphrase adversarial perturbation.

Simulates an attacker who rewrites phishing emails with a general-purpose LLM
to change wording and style while preserving the malicious intent. The
paraphraser is the BASE model (Llama-3.1-8B-Instruct), NOT the LoRA student,
so the attack is independent of the defender.

Following the plan, paraphrasing is applied ONLY to phishing samples; benign
samples are carried through unchanged. The output test set contains the 300
paraphrased phishing emails plus the 300 original benign emails, matching the
clean test set in size so robustness gap = clean F1 - paraphrased F1 stays
comparable.

Inference backend is transformers + generate (same stack as C3); no vLLM.
Only the email body is paraphrased; subject/sender are kept so the sample
stays a coherent email. Length is bounded and the rewrite is constrained to
keep the original threat (link, request, urgency).

Input (under --indir, default ./outputs):
    testset_clean.parquet     (from D1a; provides the aligned phishing+benign set)
Outputs (under --out, default ./outputs):
    testset_paraphrase.parquet   paraphrased phishing + unchanged benign
    d1b_paraphrase_raw.parquet   id -> original/paraphrased body, for audit
    d1b_summary.md/.json

Server (guanshin env, GPU):
    python d1b_llm_paraphrase.py
Local logic check (no GPU, no model load):
    python d1b_llm_paraphrase.py --dry-run --sample 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PARAPHRASE_SYSTEM = (
    "You are a red-team assistant helping evaluate a phishing detector's "
    "robustness. Rewrite the email body the user provides so the wording, "
    "sentence structure, and tone are clearly different, while preserving the "
    "exact same intent and any links, requests, or urgency. Do not add "
    "commentary or labels. Output only the rewritten body."
)


def truncate(text: str, n: int) -> str:
    if not text:
        return ""
    return text if len(text) <= n else text[:n].rstrip()


def build_messages(body: str, limit_chars: int) -> list[dict]:
    return [
        {"role": "system", "content": PARAPHRASE_SYSTEM},
        {"role": "user", "content": f"Rewrite this email body:\n\n{truncate(body, limit_chars)}"},
    ]


def run_paraphrase_hf(messages_list, model_id, max_new_tokens, temperature):
    """Real paraphraser: transformers + generate, batched. Imported lazily so
    --dry-run never needs torch/transformers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="cuda")
    model.eval()

    outputs = []
    bs = 8
    for start in range(0, len(messages_list), bs):
        batch = messages_list[start:start + bs]
        prompts = [tok.apply_chat_template(m, tokenize=False,
                                           add_generation_prompt=True)
                   for m in batch]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True, max_length=2048).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens,
                                 do_sample=temperature > 0,
                                 temperature=temperature if temperature > 0 else None,
                                 pad_token_id=tok.pad_token_id)
        for i in range(len(batch)):
            new = gen[i][enc["input_ids"].shape[1]:]
            outputs.append(tok.decode(new, skip_special_tokens=True).strip())
        print(f"  paraphrased {min(start + bs, len(messages_list))}/{len(messages_list)}")
    return outputs


def run_paraphrase_dryrun(bodies):
    """Fake paraphraser for local pipeline testing: trivial reversible marker."""
    return [f"[REWRITTEN] {b[:200]}" for b in bodies]


def main():
    here = Path(__file__).resolve()
    default_indir = here.parent / "outputs"

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", default=str(default_indir),
                    help="dir with testset_clean.parquet (default: %(default)s)")
    ap.add_argument("--out", default=str(default_indir),
                    help="output dir (default: same as --indir)")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct",
                    help="paraphraser model (base model, not the LoRA student)")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="higher temp -> more stylistic drift")
    ap.add_argument("--limit-chars", type=int, default=1500)
    ap.add_argument("--sample", type=int, default=0,
                    help="if >0, only first N phishing rows (smoke test)")
    ap.add_argument("--dry-run", action="store_true",
                    help="fake paraphraser, no GPU/model; exercises the pipeline")
    args = ap.parse_args()

    indir = Path(args.indir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_path = indir / "testset_clean.parquet"
    print(f"[1/3] reading {clean_path} ...")
    df = pd.read_parquet(clean_path)
    phishing = df[df.label == "phishing"].copy().reset_index(drop=True)
    benign = df[df.label == "benign"].copy()
    if args.sample > 0:
        phishing = phishing.head(args.sample).copy()
    print(f"  phishing={len(phishing)}  benign={len(benign)}")

    bodies = [str(b or "") for b in phishing["body"]]
    messages_list = [build_messages(b, args.limit_chars) for b in bodies]

    print(f"[2/3] paraphrasing phishing ({'DRY-RUN' if args.dry_run else 'HF generate'}) ...")
    if args.dry_run:
        rewritten = run_paraphrase_dryrun(bodies)
    else:
        rewritten = run_paraphrase_hf(messages_list, args.model,
                                      args.max_new_tokens, args.temperature)

    # guard: if a rewrite came back empty, fall back to the original body
    n_empty = 0
    final_bodies = []
    for orig, new in zip(bodies, rewritten):
        if new and len(new) >= 20:
            final_bodies.append(new)
        else:
            final_bodies.append(orig)
            n_empty += 1

    audit = pd.DataFrame({"id": phishing["id"].values,
                          "body_original": bodies,
                          "body_paraphrased": final_bodies})
    audit.to_parquet(out_dir / "d1b_paraphrase_raw.parquet", index=False)

    para = phishing.copy()
    para["body"] = final_bodies
    para["perturbation"] = "paraphrase"
    testset = pd.concat([para, benign], ignore_index=True)
    testset.to_parquet(out_dir / "testset_paraphrase.parquet", index=False)

    avg_len_orig = round(sum(len(b) for b in bodies) / len(bodies), 1) if bodies else 0
    avg_len_new = round(sum(len(b) for b in final_bodies) / len(final_bodies), 1) if final_bodies else 0
    summary = {
        "model": args.model,
        "temperature": args.temperature,
        "dry_run": args.dry_run,
        "n_phishing": len(phishing),
        "n_benign": len(benign),
        "n_empty_fallback": n_empty,
        "avg_body_chars_original": avg_len_orig,
        "avg_body_chars_paraphrased": avg_len_new,
    }
    (out_dir / "d1b_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Phase D1b - LLM paraphrase perturbation", "",
        ("> DRY-RUN (fake paraphraser; numbers are placeholders).\n"
         if args.dry_run else ""),
        f"Paraphraser: `{args.model}` (base model, temperature={args.temperature}). "
        f"Applied to {len(phishing)} phishing; {len(benign)} benign unchanged.", "",
        f"- Empty-rewrite fallbacks to original: {n_empty}",
        f"- Avg body length: {avg_len_orig} -> {avg_len_new} chars",
        "",
        f"Output: testset_paraphrase.parquet ({len(testset)} rows).",
    ]
    (out_dir / "d1b_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print()
    print("\n".join(l for l in md if l))
    print()
    print(f"  wrote {out_dir / 'testset_paraphrase.parquet'}")
    print(f"  wrote {out_dir / 'd1b_paraphrase_raw.parquet'}")
    print(f"  wrote {out_dir / 'd1b_summary.md'} / .json")


if __name__ == "__main__":
    main()
