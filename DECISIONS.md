# Decisions and Learning Log

Purpose of this project: learn to build and train an end-to-end ML system myself —
data, eval, baselines, fine-tuning, distributed training, serving, cost, and
controls — and be able to explain every trade-off in an interview. The repo is the
evidence; this file is the reasoning.

## How we work

For every phase, before running anything:

1. **Question** — what are we trying to prove or learn?
2. **Options** — at least two real alternatives, with cost/time/risk.
3. **Trade-off** — what each option gains and gives up.
4. **Decision** — Sahithya chooses; the choice and reason are logged here.
5. **Evidence** — measured numbers only, with test conditions stated.
6. **Interview line** — one sentence Sahithya can say out loud about the choice.

Muse scaffolds, explains, and reviews. Sahithya makes the calls and runs the key
steps herself (her choice, Dec 23, 2026: "Explain first, I run the key steps
myself"), so the system is hers, not a black box she watched being built.

## End-to-end system map

```text
BillSum (public) ──► freeze eval (100 test bills, seed 42) ──► baselines
                                                              │  API zero-shot
                                                              │  Qwen 3B zero-shot
                                                              │  retrieval few-shot
                                                              ▼
train split (18,949) ──► LoRA fine-tune ──► 1 GPU ──► 2 GPU DDP vs FSDP (Ray)
                                                              │
                                                              ▼
                                              vLLM serving + benchmarks
                                                              │
        every row scored on the same frozen eval: ROUGE, latency, cost/summary
                                                              │
        controls throughout: manifest hashes, secrets in env, SOC 2-aligned
        audit/lineage/deletion evidence, exact spend recorded
                                                              ▼
                              personal corpus (local CPU only, after BillSum)
```

## Decision log

### 1. Fine-tune an open-weight model, do not pretrain "from scratch"
- Options: pretrain from random weights; fine-tune open weights; only call an API.
- Trade-off: pretraining needs lab-scale data/compute and teaches little about
  product ML systems. API-only teaches integration, not training or serving.
- Decision: Qwen2.5-3B-Instruct open weights + LoRA. "Sovereign" means weights and
  data on our infrastructure, no API dependency at inference.
- Interview line: "I fine-tuned an open-weight 3B model end to end and measured it
  against a rented API on quality, latency, and cost."

### 2. BillSum first, personal corpus second
- Options: personal writing first; public benchmark first; both in parallel.
- Trade-off: personal data has no reference answers, tiny volume, and privacy
  constraints — every mistake is expensive and unmeasurable. BillSum has ground
  truth, 18,949 train examples, and can run anywhere cheaply.
- Decision: prove the pipeline on BillSum, then apply it to personal data locally.
- Interview line: "I validated the training/eval/serving pipeline on public data
  with ground truth before touching private data."

### 3. Freeze the eval set before any baseline
- Options: evaluate on random samples each time; freeze 100 test bills, seed 42.
- Trade-off: random samples make rows incomparable and invite cherry-picking.
  A frozen set is slightly less flexible but every number is comparable.
- Decision: 100 bills from the test split only (never train split, so no leakage
  into LoRA or few-shot), IDs + SHA-256 in `data/eval_manifest.json`, frozen file
  local and gitignored.
- Interview line: "Eval was frozen before baselines, from the test split, with a
  hashed manifest — no leakage, no cherry-picking."

### 4. Qwen2.5-3B, not a 7B+ model
- Options: 1.5B, 3B, 7-8B, frontier API only.
- Trade-off: bigger models score better but cost more VRAM/time and hide system
  lessons behind scale. 3B fits a 24GB GPU for LoRA, runs locally via Ollama on an
  Intel CPU for baselines, and is small enough that DDP vs FSDP differences show.
- Decision: 3B. If LoRA 3B cannot beat prompting, that is a finding, not a failure.
- Interview line: "I chose 3B deliberately — the project is about the system
  around the model, and 3B makes training, distribution, and serving measurable
  on cheap hardware."

### 5. Pay-as-you-go + hourly GPU, no subscription
- Options: Abacus/RouteLLM subscription; Claude/OpenAI subscription; pay-as-you-go
  API + hourly GPU rental; free tiers only.
- Trade-off: subscriptions bundle chat/app features we do not need and make cost
  per summary opaque. Pay-as-you-go gives exact token cost, which is itself a
  measured row in the comparison. Free tiers are fine for smoke tests but quota
  and disconnects make final measured runs unreliable.
- Decision: pay-as-you-go API for the rented baseline, hourly rental only for
  multi-GPU runs, exact spend recorded. No subscription.
- Interview line: "Cost per summary is measured from token usage, not estimated
  from a subscription."

### 6. LoRA must beat prompting, or we say so
- Options: zero-shot; retrieval few-shot; LoRA; full fine-tune.
- Trade-off: prompting is free to change and often strong; LoRA costs training
  time and can overfit, but can cut prompt tokens, latency, and per-call cost.
  Full fine-tune of 3B needs far more memory (weights + gradients + optimizer)
  than LoRA's small adapter.
- Decision: run all rows on the same frozen eval. LoRA ships only if it beats
  retrieval few-shot on quality or cost.
- Interview line: "Training had to earn its place against a retrieval few-shot
  baseline on the same frozen set."

### 7. Ray + DDP/FSDP on cheap rental, no GKE spend
- Options: GKE + Kueue enterprise cluster; SkyPilot spot orchestration; Ray Train
  on 2 rented GPUs; single GPU only.
- Trade-off: GKE/Kueue is the strongest enterprise signal but costs money and
  setup time before any learning. Ray on 2 cheap GPUs teaches worker launch,
  data sharding, checkpoint/resume, and DDP vs FSDP memory/communication
  trade-offs at a few dollars per run. Honest scope: 2-GPU proof, not
  large-cluster claims.
- Decision: cheapest full-fledged option first — Ray, DDP (full model copy per
  GPU, gradient all-reduce: pays memory to save communication) vs FSDP (sharded
  weights/gradients/optimizer: pays communication to save memory).
- Interview line: "I measured DDP vs FSDP scaling efficiency, peak VRAM, and
  checkpoint recovery on 2 GPUs with Ray Train."

### 8. Personal data stays on my own CPU
- Options: secure rented GPU; Colab/Kaggle/Vast; local Intel CPU; buy Apple Silicon.
- Trade-off: rented GPU is fast but personal writing leaves the laptop; free
  cloud is worst for privacy. Local CPU is slow and limits model/adapter size,
  but sovereignty is the point of the project. Intel 2019 Mac has no Apple
  Silicon, so no MLX.
- Decision: personal-corpus training local-only, small adapter, checkpoint/resume,
  zero/few-shot baselines first because the writing sample is very small.
- Interview line: "Public data proved the pipeline; private data never left my
  machine."

### 9. SOC 2-aligned, never "SOC 2 compliant"
- Options: claim compliance; ignore controls; implement aligned controls + evidence.
- Trade-off: SOC 2 Type II is an independent attestation over 6-12 months; a
  personal project cannot claim it honestly. Aligned controls — least-privilege
  secrets, audit log, lineage hashes, scans/SBOM, retention/deletion proof,
  vendor register — are real enterprise skills without a false claim.
- Decision: build the controls and evidence; word it precisely.
- Interview line: "Controls are SOC 2-aligned with evidence; I do not claim an
  attestation I do not have."

## Open decisions

- First baseline: local Qwen 3B ($0, slow on Intel CPU) vs pay-as-you-go API
  (exact cost, small spend) vs pause until after the Dec 28 exam.
- LoRA rank/epochs and sequence length (truncation trade-off: median bill is
  9,275 chars, so 2,048 tokens truncates long bills — measure the effect).
- Multi-GPU rental provider and hard budget cap for DDP/FSDP runs.
