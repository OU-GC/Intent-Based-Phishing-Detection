"""W15 Phase C3 - LoRA fine-tuning of the distilled student (SFT).

Fine-tunes meta-llama/Llama-3.1-8B-Instruct with a LoRA adapter on the
teacher-distilled SFT data from C2, producing the "LoRA fine-tuned" method
used in Phase D (and, with Hybrid Layer 1, the main system).

Training backend note (deviation from plan, documented in W15_plan.md):
The plan specified TRL's SFTTrainer. On the shared server, trl 1.5.1 requires
transformers >= 4.49, but transformers is pinned < 4.49 for vLLM 0.7.3 (the
C2 teacher-inference engine), so importing trl.SFTConfig fails. To respect
the pinned, vLLM-safe stack without touching other users' environment, this
script uses transformers `Trainer` + PEFT directly. The objective is the same
LoRA SFT; SFTTrainer is only a convenience wrapper over Trainer.

Pipeline:
  1. Load sft_train.jsonl / sft_val.jsonl (chat-format: system+user+assistant).
  2. Flatten each example to a single training string via the tokenizer's
     chat template, then tokenize (truncation to --max-length).
  3. Attach a LoRA adapter with PEFT, train BF16 with gradient checkpointing.
     Eval on val each epoch; keep the best adapter by val loss.
  4. Dump the full loss history (train + eval) to JSON/CSV so the training
     curve (C3 monitoring) can be plotted locally with the report engine.

Target stack: torch 2.5.1, transformers 4.48.3, peft 0.19.1, accelerate 1.0.1.

Inputs (under --indir, default ./outputs from C2):
    sft_train.jsonl, sft_val.jsonl
Outputs (under --out, default ./lora_out):
    lora_adapter/              best LoRA adapter (load on top of base model)
    training_log.json/.csv     loss history for plotting the training curve
    c3_summary.md/.json        run config + final losses + trainable params

Server (guanshin env, GPU):
    python c3_train_lora.py                 # full run
    python c3_train_lora.py --sample 64 --epochs 1 --max-steps 5 --out lora_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def make_trainer(Trainer, model, args_obj, train_ds, eval_ds, collator, tokenizer):
    """Construct Trainer, tolerating the processing_class<->tokenizer rename."""
    common = dict(model=model, args=args_obj, train_dataset=train_ds,
                  eval_dataset=eval_ds, data_collator=collator)
    try:
        return Trainer(processing_class=tokenizer, **common)
    except TypeError:
        return Trainer(tokenizer=tokenizer, **common)


def main():
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              DataCollatorForLanguageModeling, Trainer,
                              TrainingArguments)

    here = Path(__file__).resolve()
    default_indir = here.parent / "outputs"

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", default=str(default_indir),
                    help="dir with sft_train.jsonl / sft_val.jsonl (default: %(default)s)")
    ap.add_argument("--out", default=str(here.parent / "lora_out"),
                    help="output dir (default: %(default)s)")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    # LoRA
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    # optimisation
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4,
                    help="per-device train batch size; lower if OOM")
    ap.add_argument("--grad-accum", type=int, default=4,
                    help="gradient accumulation steps (effective batch = bs*accum)")
    ap.add_argument("--max-length", type=int, default=1280,
                    help="max sequence length (emails truncated in C2 keep this small)")
    ap.add_argument("--optim", default="adamw_torch",
                    help="optimizer; use paged_adamw_8bit only if bitsandbytes is installed")
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="cap training steps (smoke test); -1 = full epochs")
    ap.add_argument("--sample", type=int, default=0,
                    help="if >0, use only first N train rows (smoke test)")
    ap.add_argument("--seed", type=int, default=20250530)
    args = ap.parse_args()

    indir = Path(args.indir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "lora_adapter"

    train_path = indir / "sft_train.jsonl"
    val_path = indir / "sft_val.jsonl"
    print(f"[1/5] loading SFT data\n  train: {train_path}\n  val:   {val_path}")
    ds = load_dataset("json", data_files={"train": str(train_path),
                                          "val": str(val_path)})
    if args.sample > 0:
        ds["train"] = ds["train"].select(range(min(args.sample, len(ds["train"]))))
    print(f"  train={len(ds['train']):,}  val={len(ds['val']):,}")

    print(f"[2/5] loading tokenizer + base model ({args.model}) ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def to_text(example):
        return {"text": tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False)}

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    ds = ds.map(to_text, remove_columns=["messages"])
    ds = ds.map(tok, batched=True, remove_columns=["text"])

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False  # required with gradient checkpointing

    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    # needed for gradient checkpointing + PEFT to propagate grads to the adapter
    model.enable_input_require_grads()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  trainable params: {trainable:,} / {total:,} "
          f"({100*trainable/total:.3f}%)")

    print("[3/5] configuring Trainer ...")
    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim=args.optim,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
    )

    # mlm=False -> labels = input_ids (causal LM), pad positions masked to -100
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = make_trainer(Trainer, model, targs, ds["train"], ds["val"],
                           collator, tokenizer)

    print("[4/5] training ...")
    trainer.train()

    print(f"[5/5] saving best adapter -> {adapter_dir}")
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log = trainer.state.log_history
    (out_dir / "training_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8")
    keys = sorted({k for row in log for k in row})
    with (out_dir / "training_log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log)

    train_losses = [(r.get("step"), r["loss"]) for r in log if "loss" in r]
    eval_losses = [(r.get("step"), r["eval_loss"]) for r in log if "eval_loss" in r]
    summary = {
        "model": args.model,
        "backend": "transformers.Trainer + PEFT (TRL bypassed; see W15_plan.md)",
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha,
                 "dropout": args.lora_dropout},
        "optim": {"name": args.optim, "lr": args.lr, "epochs": args.epochs,
                  "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                  "effective_batch": args.batch_size * args.grad_accum,
                  "max_length": args.max_length},
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_pct": round(100 * trainable / total, 4),
        "n_train": len(ds["train"]),
        "n_val": len(ds["val"]),
        "final_train_loss": train_losses[-1][1] if train_losses else None,
        "final_eval_loss": eval_losses[-1][1] if eval_losses else None,
        "best_eval_loss": min((l for _, l in eval_losses), default=None),
    }
    (out_dir / "c3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Phase C3 - LoRA fine-tuning summary", "",
        f"Base: `{args.model}` (BF16), backend: transformers Trainer + PEFT. "
        f"LoRA r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}. "
        f"optim={args.optim}, lr={args.lr}, epochs={args.epochs}, "
        f"effective batch={args.batch_size * args.grad_accum}.", "",
        f"- Trainable params: {trainable:,} / {total:,} "
        f"({100*trainable/total:.3f}%)",
        f"- Train / val examples: {len(ds['train']):,} / {len(ds['val']):,}",
        f"- Final train loss: {summary['final_train_loss']}",
        f"- Final eval loss: {summary['final_eval_loss']}",
        f"- Best eval loss: {summary['best_eval_loss']}",
        "",
        "Adapter saved to `lora_adapter/`. Loss history in "
        "`training_log.{json,csv}` for plotting the training curve.",
    ]
    (out_dir / "c3_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print()
    print("\n".join(md))
    print()
    print(f"  wrote {adapter_dir}")
    print(f"  wrote {out_dir / 'training_log.json'} / .csv")
    print(f"  wrote {out_dir / 'c3_summary.md'} / .json")


if __name__ == "__main__":
    main()
