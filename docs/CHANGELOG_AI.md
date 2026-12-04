# AI change log

## 2026-12-04 — Mistral runs for passage_02

- Ran `run_experiment.py run --experiment all --passage passage_02` on Ollama `mistral:7b-instruct-v0.3-q4_K_M`. A, B and C each finished 3/3 with `finish_reason=stop` and no warnings.
- Folders: `20261204T111543Z_A-baseline_…`, `20261204T111648Z_B-constitutional_…`, `20261204T111750Z_C-self_critique_…`.
- Word counts stayed over the 400-word target except B repeat 01 (352). C revisions were 557 / 555 / 502 words.
- These folders contain passage_02 only, matching the earlier passage_01-only runs. Review still needs both passages in one folder.

## 2026-12-04 — First Mistral runs (passage_01 only)

- Ran `run_experiment.py run --experiment all --passage passage_01`: A, B and C each 3/3 ok.
- Observation: seed pairing is not bit-reproducible. C's initial drafts matched A for repeat 01 only. This is documented in PROJECT_CONTEXT.
- Observation: B briefs were shorter (242–397 words); A and C briefs were often over 400.

## 2026-12-04 — Local Mistral provider and Experiments A/B/C

**Why:** To compare GPT pilot results with a locally deployed open model, and to test whether constitutional prompting and constitutional self-critique improve the retention of intersectional content.

**What changed**

- Added `pilot/settings.py`, which loads TOML settings, the constitution and templates and validates required fields and placeholders.
- Added `pilot/providers.py`, with `OllamaProvider` (local, no key) and `OpenAIProvider` behind one interface. It provides connection/model checks, timeouts, typed errors, a context-fit pre-check and output warnings.
- Added `pilot/experiments.py`, with A/B/C prompt construction, the sample loop, `run_config.json`, per-call `run_log.jsonl`, `stages/` for C, and failure artifacts that keep partial progress.
- Added `run_experiment.py` CLI (`check`, `dry-run`, `run`).
- Added `config/experiments.toml`, `config/constitution.toml` and `config/templates/{constitutional_system,critique,revision}.txt`.
- Added `tests/test_experiments.py` and `tests/test_providers.py`.
- Updated `README.md` (setup and usage), `requirements.txt` (`tomli` for Python 3.10) and the `pilot/__init__.py` docstring.
- Unchanged: `run_pilot.py`, `pilot/runner.py`, `pilot/human_review.py`, `prompts/`, `data/`, `evaluation/`, `runs/20261029T151552Z/`.

**Decisions**

- Reuse the pilot's file naming so the human-review rubric works without modification.
- Experiment C's initial brief uses the baseline prompt by default (`initial_prompt = "baseline"`), so the constitution enters through critique and revision. Set it to `"constitutional"` to start from B's prompt.
- Ollama access uses stdlib `urllib`. The installed `openai` 3.x vendors `httpx2`, so depending on `httpx` directly would have been fragile.
- `num_ctx = 16384`, because Ollama's default of 4096 truncates the passages.

**Failed approaches**

- Starting `ollama serve` / `ollama pull` as background processes from the agent shell: the processes were killed immediately. `brew services start ollama` plus a foreground pull worked.

**Verification**

- `pytest -q`: 38 passed.
- `python run_experiment.py check`: OK (Ollama 0.20.2, model digest `6577803aa9a0…`, Q4_K_M).
- `python run_experiment.py dry-run --experiment all`: 6 / 6 / 18 calls planned.
- Real smoke run (C, passage_02, 1 repeat, written to `/tmp`, not committed): 3 stages saved, response readable by `pilot.human_review`.
