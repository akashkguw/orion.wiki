# Orion Wiki — Home

Welcome to the Orion wiki. This space documents **how to work in this repo** (not private project details).  
If something is missing, add it here—keep it practical and reproducible.

---

## What Orion is
Orion is a research codebase for experimenting with **efficient long-context, decoder-only Transformers** using:
- multiple attention backends (dense / window / structured sparse)
- optional stability controls (norm-related toggles)
- standardized evaluation and benchmarking

---

## Repo layout (expected)
- `orion/` — library code (model, attention, training, eval)
- `configs/` — run configs (yaml/json)
- `scripts/` — helper scripts (launch, sweep, analysis)
- `tests/` — unit tests + smoke tests
- `runs/` — outputs (logs, checkpoints, metrics summaries)
- `artifacts/` — figures/tables for slides and report (generated)

---

## How we work (quick rules)
- **Config-driven**: if it changes behavior, it goes in a config.
- **Reproducible**: logs must include commit hash + config snapshot/hash + seed.
- **Small PRs**: keep PRs narrow; one feature at a time.
- **No sensitive info**: no internal data paths, tokens, or private benchmarks in docs/issues.

---
