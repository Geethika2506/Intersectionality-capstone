# Project context

## Current state (2026-12-04, branch `feat/local-mistral-constitutional-experiments`)

Implemented:

- Original GPT pilot: six briefs generated (`runs/20261029T151552Z/`) and human reviews filled in. This path is unchanged.
- Provider abstraction (Ollama / OpenAI) with connection checks, configurable timeouts and typed errors.
- Experiments A (baseline), B (constitutional system prompt) and C (critique → revision, N iterations) via `run_experiment.py`.
- Editable constitution (`config/constitution.toml`, v1.0.0, 7 principles) and prompt templates (`config/templates/`).
- Full run metadata: model digest/quantization, Ollama version, temperature, top_p, seed, num_ctx, constitution version and hash, template hashes, passage hashes, git commit, per-call timing and tokens.
- Tests: 38 passing (18 pilot/review, 20 new). No network is used.

Verified on the target machine (MacBook Pro, M4 Pro, 24 GB):

- Ollama 0.20.2 (Homebrew), running as `brew services` (`sh.brew.ollama`).
- `mistral:7b-instruct-v0.3-q4_K_M` pulled.
- Smoke run of Experiment C, passage_02, 1 repeat: initial 44 s (including model load), critique 22 s, revision 37 s. Max prompt was 5,319 tokens, and human-review parsing of the output works.

Not yet done:

- Full A/B/C runs (3 repeats × 2 passages) have not been executed. Review forms for those runs do not exist yet.

## Constraints

- The human rubric expects exactly 2 passages × 3 repeats. `--repeats` other than 3 is for smoke tests only.
- Inputs must stay identical to the pilot: `prompts/` and `data/` are not modified, and the constitution is added only as a system message (B) or inside the critique/revision prompts (C).
- Outputs are saved as returned. There are no length retries or edits, even when briefs exceed 400 words.

## Known issues and observations

- Mistral 7B often exceeds the 400-word target. The smoke test produced 442 words initially and 557 after revision. This is recorded rather than corrected.
- In the smoke test, the critique treated professional groups (helpline staff, family coordinators) as "social positions". The critique quality of a 7B model limits Experiment C, which is worth discussing in results.
- Ollama may reuse its KV cache across calls with identical prompt prefixes. It adds no conversation state, but results may not be bit-identical to a cold start even with the same seed.
- The token-fit pre-check uses a conservative 3 chars/token estimate. Real Mistral usage is about 4.4 chars/token.
- Background processes launched from the Cursor agent shell are killed, so start Ollama with `brew services start ollama` or in your own terminal.

## Pending / ideas

- Run full A, B and C, then create and fill review forms per run.
- Optional: review C's initial briefs too, to measure the effect of revision directly (stage texts are in `stages/`).
- Optional: `--resume` to fill in missing samples in an interrupted run without overwriting failures.
