"""Freeze the BillSum eval set. Run once, before any baseline.

Draws from the test split only, so nothing here can leak into LoRA training
(train split) or retrieval few-shot examples (train split).
Refuses to overwrite an existing frozen set.
"""
import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    out = ROOT / "data" / "eval_frozen.jsonl"
    if out.exists():
        raise SystemExit(f"{out} already exists — the eval set is frozen. "
                         "Delete it deliberately if you really mean to refreeze.")

    from datasets import load_dataset

    ds = load_dataset("FiscalNote/billsum", split=args.split)
    rng = random.Random(args.seed)
    idx = sorted(rng.sample(range(len(ds)), args.n))

    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("w") as f:
        for i in idx:
            row = {"id": i, "title": ds[i]["title"], "text": ds[i]["text"],
                   "summary": ds[i]["summary"]}
            rows.append(row)
            f.write(json.dumps(row) + "\n")

    manifest = {
        "dataset": "FiscalNote/billsum",
        "split": args.split,
        "seed": args.seed,
        "n": args.n,
        "ids": idx,
        "eval_file_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "bill_chars_median": int(statistics.median(len(r["text"]) for r in rows)),
        "bill_chars_max": max(len(r["text"]) for r in rows),
        "summary_words_median": int(statistics.median(len(r["summary"].split()) for r in rows)),
    }
    (ROOT / "data" / "eval_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
