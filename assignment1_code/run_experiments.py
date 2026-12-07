"""Run every prompting strategy on every paper pair and save JSON outputs.

Examples:
    python run_experiments.py                         # Grok (xAI), all pairs, all strategies
    python run_experiments.py --strategies zero_shot few_shot
    python run_experiments.py --model grok-4.3-latest
    python run_experiments.py --backend anthropic     # Claude instead
    python run_experiments.py --dry-run               # only write the prompts, no API calls
"""

import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from llm import BACKENDS
from prompts import CONFLICT_TYPES, STRATEGIES

ROOT = Path(__file__).resolve().parent
REQUIRED_FIELDS = ["conflicting_claim", "conflict_type", "explanation"]


def load_dotenv(path=ROOT / ".env"):
    """Load KEY=value lines from .env into the environment (keeps secrets out of the code)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_pairs(pair_ids=None):
    pairs = json.loads((ROOT / "data" / "pairs.json").read_text(encoding="utf-8"))
    if pair_ids:
        pairs = [p for p in pairs if p["pair_id"] in pair_ids]
    for p in pairs:
        for side in ("paper_a", "paper_b"):
            p[side]["text"] = (ROOT / p[side]["text_file"]).read_text(encoding="utf-8")
    return pairs


def parse_json_answer(raw):
    """Parse the model's answer. Tolerates code fences or text around the JSON
    (relevant for back ends without guaranteed structured output)."""
    if not raw:
        return None, "empty response"
    try:
        return json.loads(raw), None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0)), None
        except json.JSONDecodeError as e:
            return None, f"invalid JSON: {e}"
    return None, "no JSON object found"


def validate(answer):
    problems = []
    for field in REQUIRED_FIELDS:
        if not answer.get(field):
            problems.append(f"missing field '{field}'")
    if answer.get("conflict_type") and answer["conflict_type"] not in CONFLICT_TYPES:
        problems.append(f"unknown conflict_type '{answer['conflict_type']}'")
    expl = answer.get("explanation") or ""
    n_sentences = len([s for s in re.split(r"(?<=[.!?])\s+", expl.strip()) if s])
    if expl and not 2 <= n_sentences <= 4:
        problems.append(f"explanation has {n_sentences} sentences (expected 2-4)")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=BACKENDS, default="xai")
    ap.add_argument("--model", help="model id (default depends on back end)")
    ap.add_argument("--effort", default="medium", help="Claude effort level: low|medium|high|xhigh|max")
    ap.add_argument("--no-fallback", action="store_true", help="Claude: disable server-side refusal fallback")
    ap.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    ap.add_argument("--pairs", nargs="+", help="pair ids to run (default: all)")
    ap.add_argument("--out", default=str(ROOT / "outputs"), help="output directory")
    ap.add_argument("--dry-run", action="store_true", help="write the prompts only, call no model")
    args = ap.parse_args()
    load_dotenv()

    pairs = load_pairs(args.pairs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    backend = None
    if not args.dry_run:
        backend = BACKENDS[args.backend](
            model=args.model, effort=args.effort, use_fallback=not args.no_fallback
        )

    summary_rows = []
    for pair in pairs:
        for strategy_name in args.strategies:
            system, user, schema = STRATEGIES[strategy_name](
                pair["paper_a"]["text"], pair["paper_b"]["text"]
            )
            stem = f"{pair['pair_id']}__{strategy_name}"

            if args.dry_run:
                (out_dir / f"{stem}.prompt.txt").write_text(
                    f"=== SYSTEM ===\n{system}\n\n=== USER ===\n{user}\n", encoding="utf-8"
                )
                print(f"[dry-run] wrote {stem}.prompt.txt")
                continue

            print(f"Running {stem} on {backend.model} ...", flush=True)
            try:
                raw, meta = backend.generate(system, user, schema)
                error = None
            except Exception as e:  # keep going with the other runs
                raw, meta, error = "", {}, f"{type(e).__name__}: {e}"

            answer, parse_error = parse_json_answer(raw) if not error else (None, None)
            problems = validate(answer) if answer else []

            record = {
                "pair_id": pair["pair_id"],
                "strategy": strategy_name,
                "backend": args.backend,
                "model": meta.get("model", backend.model),
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "paper_a": {k: v for k, v in pair["paper_a"].items() if k != "text"},
                "paper_b": {k: v for k, v in pair["paper_b"].items() if k != "text"},
                "output": (
                    {k: answer.get(k) for k in REQUIRED_FIELDS} if answer else None
                ),
                "full_answer": answer,
                "validation_problems": problems,
                "error": error or parse_error,
                "meta": meta,
                "prompt": {"system": system, "user": user},
                "raw_response": raw,
            }
            (out_dir / f"{stem}.json").write_text(
                json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            status = record["error"] or ("ok" if not problems else "; ".join(problems))
            print(f"  -> {status}")
            out = record["output"] or {}
            summary_rows.append(
                {
                    "pair_id": pair["pair_id"],
                    "strategy": strategy_name,
                    "model": record["model"],
                    "conflict_type": out.get("conflict_type", ""),
                    "conflicting_claim": out.get("conflicting_claim", ""),
                    "explanation": out.get("explanation", ""),
                    "status": status,
                }
            )

    if summary_rows:
        with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nWrote {len(summary_rows)} results to {out_dir}/ (see summary.csv)")
        failed = [r for r in summary_rows if not r["conflict_type"]]
        if failed:
            print(f"{len(failed)} run(s) produced no usable answer.")
            sys.exit(1)


if __name__ == "__main__":
    main()
