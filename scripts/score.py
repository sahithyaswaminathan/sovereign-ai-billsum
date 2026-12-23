"""Score a run file: ROUGE-1/2/L, length, latency, cost. Same ruler every row."""
import argparse
import json
import statistics
from pathlib import Path


def pct(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_file")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.run_file).read_text().splitlines()]
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = {k: [] for k in ("rouge1", "rouge2", "rougeL")}
    for row in rows:
        s = scorer.score(row["reference"], row["output"])
        for k in scores:
            scores[k].append(s[k].fmeasure)

    lat = [r["latency_s"] for r in rows]
    print(f"n = {len(rows)}  (keep this with every number)")
    for k, v in scores.items():
        print(f"{k}: {statistics.mean(v):.4f}")
    print(f"output words (median): {int(statistics.median(len(r['output'].split()) for r in rows))}")
    print(f"reference words (median): {int(statistics.median(len(r['reference'].split()) for r in rows))}")
    print(f"latency p50/p95: {pct(lat, 0.5):.2f}s / {pct(lat, 0.95):.2f}s")
    print(f"mean cost per summary: ${statistics.mean(r['cost_usd'] for r in rows):.4f}")
    print(f"truncated inputs: {sum(r['truncated_input'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
