"""Run one system over the frozen eval set and log every output.

Backends:
  api     any OpenAI-compatible pay-as-you-go endpoint (key in OPENAI_API_KEY)
  ollama  local model, e.g. qwen2.5:3b — cost is $0, latency is the story

Smoke-test first:  --limit 5
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prompts import build_prompt  # noqa: E402


def call_api(model: str, prompt: str, base_url: str) -> tuple[str, dict]:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("Set OPENAI_API_KEY in your environment (never in code).")
    r = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}],
              "temperature": 0},
        timeout=180,
    )
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"], data.get("usage", {})


def call_ollama(model: str, prompt: str) -> tuple[str, dict]:
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": prompt, "stream": False,
              "options": {"temperature": 0}},
        timeout=600,
    )
    r.raise_for_status()
    data = r.json()
    usage = {"prompt_tokens": data.get("prompt_eval_count"),
             "completion_tokens": data.get("eval_count")}
    return data["response"], usage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["api", "ollama"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--limit", type=int, default=None, help="smoke-test subset")
    ap.add_argument("--price-in-per-1m", type=float, default=0.0,
                    help="USD per 1M input tokens, from your provider's pricing page")
    ap.add_argument("--price-out-per-1m", type=float, default=0.0)
    ap.add_argument("--label", default=None, help="row label, e.g. api-zero-shot")
    args = ap.parse_args()

    eval_path = ROOT / "data" / "eval_frozen.jsonl"
    if not eval_path.exists():
        raise SystemExit("No frozen eval set. Run scripts/freeze_eval.py first.")
    rows = [json.loads(line) for line in eval_path.read_text().splitlines()]
    if args.limit:
        rows = rows[: args.limit]

    label = args.label or f"{args.backend}-{args.model.replace('/', '-')}"
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    out = ROOT / "results" / f"{label}-{stamp}.jsonl"
    out.parent.mkdir(exist_ok=True)

    total_cost = 0.0
    with out.open("w") as f:
        for n, row in enumerate(rows, 1):
            prompt, truncated = build_prompt(row["text"])
            start = time.time()
            if args.backend == "api":
                text, usage = call_api(args.model, prompt, args.base_url)
            else:
                text, usage = call_ollama(args.model, prompt)
            latency = time.time() - start
            cost = ((usage.get("prompt_tokens") or 0) * args.price_in_per_1m
                    + (usage.get("completion_tokens") or 0) * args.price_out_per_1m) / 1e6
            total_cost += cost
            f.write(json.dumps({
                "id": row["id"], "reference": row["summary"], "output": text,
                "latency_s": round(latency, 3), "usage": usage,
                "cost_usd": round(cost, 6), "truncated_input": truncated,
                "backend": args.backend, "model": args.model,
            }) + "\n")
            print(f"{n}/{len(rows)} id={row['id']} {latency:.1f}s ${cost:.4f}")
    print(f"\nWrote {out}\nTotal cost: ${total_cost:.4f} for {len(rows)} summaries")


if __name__ == "__main__":
    main()
