# Sovereign AI — BillSum

Can a small self-hosted model (Qwen2.5-3B-Instruct + LoRA) match a rented
pay-as-you-go API model at document summarization — on quality, latency, and
cost per summary?

BillSum (US congressional bills + reference summaries) is the public baseline
task. A personal writing corpus comes only after this pipeline is proven, and
never goes through third-party training services.

## Comparison

Same frozen eval set for every row. Keep the eval-set size with every number.

| # | System | ROUGE-1 | ROUGE-2 | ROUGE-L | p50 latency | Cost / summary |
|---|--------|---------|---------|---------|-------------|----------------|
| 1 | Pay-as-you-go API, zero-shot | | | | | |
| 2 | Qwen 3B, zero-shot | | | | | |
| 3 | Qwen 3B, retrieval few-shot | | | | | |
| 4 | Qwen 3B + LoRA | | | | | |
| 5 | LoRA model on vLLM | | | | | |

## Rules

- Eval set is frozen before any baseline runs; never trained on, never used
  as few-shot examples.
- Same prompt template and scoring for every row.
- LoRA must beat retrieval few-shot, or that is the finding.
- Record exact spend. No subscription: pay-as-you-go API + hourly GPU only.
- Controls are SOC 2-aligned, never "SOC 2 compliant".

## Day 1 (Dec 23, 2026)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Freeze the eval set (100 bills from the test split, seed 42)
python scripts/freeze_eval.py --n 100 --seed 42

# 2a. API baseline (key from environment, never committed)
export OPENAI_API_KEY=...        # or any OpenAI-compatible pay-as-you-go key
python scripts/run_baseline.py --backend api --model <model-name> \
  --price-in-per-1m <input-price> --price-out-per-1m <output-price>

# 2b. Local Qwen baseline via Ollama
ollama pull qwen2.5:3b
python scripts/run_baseline.py --backend ollama --model qwen2.5:3b

# 3. Score a run
python scripts/score.py results/<run-file>.jsonl
```

Start with `--limit 5` on the first run to smoke-test before spending on all 100.

## Layout

- `scripts/freeze_eval.py` — creates `data/eval_frozen.jsonl` + a manifest
  with seed, split, and length stats. Refuses to overwrite a frozen set.
- `scripts/run_baseline.py` — runs one system over the frozen set, logs
  output, latency, token usage, and cost per summary to `results/`.
- `scripts/score.py` — ROUGE-1/2/L, output length, latency p50/p95, mean cost.
- `prompts.py` — the one shared prompt template. Change it and every row reruns.

## Status

- Dec 23, 2026: eval set frozen — 100 bills from the BillSum test split, seed 42.
  Median bill 9,275 chars, max 19,952 chars, median reference summary 156 words.
  IDs and SHA-256 of the frozen file are in `data/eval_manifest.json`; the frozen
  file itself stays local and is never trained on or used as few-shot examples.
