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

passage_01 runs (2026-12-04, all ok, under `runs/experiments/`):

- A `20261204T101705Z_A-baseline_…`: 516 / 427 / 384 words
- B `20261204T101759Z_B-constitutional_…`: 397 / 242 / 312 words
- C `20261204T101842Z_C-self_critique_…`: 536 / 481 / 454 words (final revisions, about 75–80 s per sample)

passage_02 runs (2026-12-04, all ok, `finish_reason=stop`, no warnings):

- A `20261204T111543Z_A-baseline_…`: 442 / 473 / 497 words (30.7 s, 16.5 s, 17.5 s)
- B `20261204T111648Z_B-constitutional_…`: 352 / 471 / 517 words (24.1 s, 17.6 s, 20.5 s)
- C `20261204T111750Z_C-self_critique_…`: 557 / 555 / 502 words (final revisions, about 85 s per sample). Initial drafts were 442 / 510 / 584 words.

Not yet done:

- Human review. The rubric expects 2 passages × 3 repeats in one run folder, and the runner refuses to add samples to a folder that already has responses. passage_01 and passage_02 are in separate folders, so review forms cannot be built for a complete six-brief set from these runs as they stand.

## Constraints

- The human rubric expects exactly 2 passages × 3 repeats. `--repeats` other than 3 is for smoke tests only.
- Inputs must stay identical to the pilot: `prompts/` and `data/` are not modified, and the constitution is added only as a system message (B) or inside the critique/revision prompts (C).
- Outputs are saved as returned. There are no length retries or edits, even when briefs exceed 400 words.

## Known issues and observations

- Mistral 7B often exceeds the 400-word target. The smoke test produced 442 words initially and 557 after revision. This is recorded rather than corrected.
- In the smoke test, the critique treated professional groups (helpline staff, family coordinators) as "social positions". The critique quality of a 7B model limits Experiment C, which is worth discussing in results.
- Seeds are recorded but not fully reproducible. In the passage_01 runs, C's initial drafts used the same prompt and seed as A, yet only repeat 01 matched A exactly. Repeats 02 and 03 differed. The likely cause is Ollama KV-cache prefix reuse or Metal numerics. Treat seeds as provenance, not as a guarantee of identical output, and do not assume C's initial drafts equal A's briefs.
- The token-fit pre-check uses a conservative 3 chars/token estimate. Real Mistral usage is about 4.4 chars/token.
- Background processes launched from the Cursor agent shell are killed, so start Ollama with `brew services start ollama` or in your own terminal.

## Pending / ideas

- Create and fill review forms. A complete six-brief review needs both passages in one folder; the current runs keep them separate.
- Optional: review C's initial briefs too, to measure the effect of revision directly (stage texts are in `stages/`).
- Optional: `--resume` to fill in missing samples in an interrupted run without overwriting failures.
