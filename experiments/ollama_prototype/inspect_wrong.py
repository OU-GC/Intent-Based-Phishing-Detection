"""Quick inspector — list rows where model label != ground truth."""
import csv
from pathlib import Path

CSV = Path(__file__).parent / "outputs" / "responses.csv"

rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
wrong = [r for r in rows if r["schema_ok"] == "True" and r["model_label"] != r["label_truth"]]
print(f"total rows: {len(rows)}, wrong-label rows: {len(wrong)}")
print()
for r in wrong:
    print(f"sample_idx={r['sample_idx']}  id={r['sample_id']}  condition={r['condition']}")
    print(f"  truth={r['label_truth']}  model={r['model_label']}/{r['model_intent']}")
    print(f"  raw: {r['raw_output'][:300]}...")
    print()
