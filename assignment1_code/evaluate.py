"""Compare model outputs with your gold labels and build the results table.

Reads   gold/<pair_id>.json          (your gold labels, one file per pair)
        outputs/<pair_id>__<strategy>.json
        manual_scores.csv            (optional; your manual judgements)
Writes  results_table.csv and results_table.md

Conflict type is checked automatically. Whether the conflicting claim is
right and the 1-5 explanation score are your manual judgements: run this once,
fill in the claim_correct and explanation_score columns of the generated
manual_scores.csv, then run it again to get the final table.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GOLD_DIR = ROOT / "gold"
OUT_DIR = ROOT / "outputs"
MANUAL = ROOT / "manual_scores.csv"


def load_gold():
    gold = {}
    for path in sorted(GOLD_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        # Gold files may use the assignment's "lastname-pairN" ids; map them to
        # the run's pair ids with an optional "run_pair_id" field, else use the
        # file name (e.g. gold/debt.json -> debt).
        gold[data.get("run_pair_id", path.stem)] = data
    return gold


def load_manual():
    if not MANUAL.exists():
        return {}
    with open(MANUAL, newline="", encoding="utf-8") as f:
        return {(r["pair_id"], r["strategy"]): r for r in csv.DictReader(f)}


def main():
    gold = load_gold()
    manual = load_manual()
    rows = []
    for path in sorted(OUT_DIR.glob("*__*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        out = rec.get("output") or {}
        g = gold.get(rec["pair_id"], {})
        m = manual.get((rec["pair_id"], rec["strategy"]), {})
        gold_type = g.get("conflict_type", "")
        pred_type = out.get("conflict_type", "")
        rows.append(
            {
                "pair_id": rec["pair_id"],
                "strategy": rec["strategy"],
                "model": rec.get("model", ""),
                "gold_type": gold_type,
                "predicted_type": pred_type,
                "type_correct": ("yes" if pred_type == gold_type else "no") if gold_type else "",
                "gold_claim": g.get("conflicting_claim", ""),
                "predicted_claim": out.get("conflicting_claim", ""),
                "claim_correct": m.get("claim_correct", ""),
                "explanation_score": m.get("explanation_score", ""),
            }
        )

    if not rows:
        print("No outputs found. Run run_experiments.py first.")
        return

    fields = list(rows[0])
    with open(ROOT / "results_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    if not MANUAL.exists():
        with open(MANUAL, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["pair_id", "strategy", "predicted_claim", "claim_correct", "explanation_score"])
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in w.fieldnames})
        print(f"Created {MANUAL.name}: fill in claim_correct (yes/partly/no) and explanation_score (1-5), then re-run.")

    md_cols = ["pair_id", "strategy", "gold_type", "predicted_type", "type_correct", "claim_correct", "explanation_score"]
    lines = ["| " + " | ".join(md_cols) + " |", "|" + "---|" * len(md_cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in md_cols) + " |")
    (ROOT / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if not gold:
        print("\nNote: no gold labels found in gold/. Add gold/<pair_id>.json files to score conflict types.")


if __name__ == "__main__":
    main()
