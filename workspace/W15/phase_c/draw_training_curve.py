"""Draw the C3 LoRA training curve (W15 report p.2, fulfils C3 monitoring).

Reads training_log.csv (transformers Trainer log_history) and plots train loss
(per logging step) and eval loss (per epoch) on a shared step axis.

Matplotlib only, Agg backend, 300 DPI -- same conventions as the W14 report
engine draw_figure.py. Run locally (no GPU needed):

    python draw_training_curve.py
    python draw_training_curve.py --log <path/to/training_log.csv> --out <png>
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_curve(csv_path: Path):
    train_steps, train_loss, eval_steps, eval_loss = [], [], [], []
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            step = r.get("step")
            if not step:
                continue
            step = int(float(step))
            if r.get("loss"):
                train_steps.append(step)
                train_loss.append(float(r["loss"]))
            if r.get("eval_loss"):
                eval_steps.append(step)
                eval_loss.append(float(r["eval_loss"]))
    # de-duplicate eval points (keep first occurrence per step), sort
    seen = {}
    for s, l in zip(eval_steps, eval_loss):
        seen.setdefault(s, l)
    eval_steps = sorted(seen)
    eval_loss = [seen[s] for s in eval_steps]
    return train_steps, train_loss, eval_steps, eval_loss


def main():
    here = Path(__file__).resolve()
    default_log = here.parent / "lora_out" / "training_log.csv"
    default_out = here.parents[3] / "report" / "image" / "figure2_training_curve.png"

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=str(default_log))
    ap.add_argument("--out", default=str(default_out))
    args = ap.parse_args()

    csv_path = Path(args.log)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ts, tl, es, el = load_curve(csv_path)
    print(f"loaded {len(tl)} train points, {len(el)} eval points from {csv_path}")

    fig, ax = plt.subplots(figsize=(7.0, 4.3), dpi=300)
    ax.plot(ts, tl, color="#2c6fbb", lw=1.4, label="Training loss (per 10 steps)")
    ax.plot(es, el, color="#d1495b", lw=1.8, marker="o", ms=6,
            label="Validation loss (per epoch)")

    # annotate the best eval point
    if el:
        bi = min(range(len(el)), key=lambda i: el[i])
        ax.annotate(f"best val = {el[bi]:.4f}",
                    xy=(es[bi], el[bi]), xytext=(es[bi], el[bi] + 0.25),
                    ha="center", fontsize=8, color="#d1495b",
                    arrowprops=dict(arrowstyle="->", color="#d1495b", lw=0.8))

    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("LoRA fine-tuning curve (Llama-3.1-8B, r=16, 3 epochs)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
