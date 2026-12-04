# Architecture

## Purpose

Generate 400-word policy briefs from two coded GREVIO passages (Spain), then evaluate how well each brief retains intersectional content using a human rubric. There are two generation paths that share inputs, artifact formats and review:

1. **Original GPT pilot** (`run_pilot.py`): six OpenAI Responses calls to `gpt-6.1-sol`. This path is frozen for reproducibility. Results are in `runs/20261029T151552Z/`.
2. **Experiments A/B/C** (`run_experiment.py`): baseline, constitutional prompting and constitutional self-critique. They run on a configurable provider: local Mistral via Ollama (default) or GPT.

## Components

| Module | Role |
|---|---|
| `pilot/config.py` | Paths, passage ids, repeats (3), pilot model constants, placeholder markers |
| `pilot/passages.py` | `PassageBundle` loads `prompts/<id>.txt` + `data/<id>.txt`. `model_input_text()` = prompt, `---`, source (the single user message) |
| `pilot/requests.py` | `PlannedRequest`, `artifact_stem` (`passage_XX_repeat_NN`) |
| `pilot/storage.py` | Artifact paths, no-overwrite guards, run log, response text extraction |
| `pilot/runner.py` | Original pilot loop (OpenAI client directly, stop on first error) |
| `pilot/settings.py` | Loads `config/experiments.toml`, `config/constitution.toml` and `config/templates/*.txt`. `{{field}}` substitution (not `str.format`, because sources contain braces) |
| `pilot/providers.py` | `Provider` protocol, `OllamaProvider` (stdlib `urllib`, `/api/chat`, `stream=false`), `OpenAIProvider` (Responses API; system message → `instructions`). Typed errors: connection, timeout, response, config |
| `pilot/experiments.py` | Prompt construction for A/B/C, sample loop, artifacts, run metadata |
| `pilot/human_review.py` | Review forms + summary from `*_response.json` (unchanged). Works on pilot and experiment folders |
| `run_experiment.py` | CLI: `check`, `dry-run`, `run` |

## Data flow (experiments)

```
prompts/<id>.txt + data/<id>.txt ──► PassageBundle.model_input_text()  (identical to pilot input)
config/constitution.toml + templates ──► system prompt (B, optional C initial), critique, revision prompts
                     │
                     ▼
        Provider.generate(messages, temperature, seed)   ← fresh request per call, no history
                     │
   A/B: 1 call ──────┤
   C:   initial → (critique_i → revision_i) × N
                     ▼
runs/experiments/<UTC>_<exp>_<model>/
  run_config.json, run_log.jsonl, *_request.json, *_response.json (output_text = final brief),
  stages/*.json (C), *_failure.json
                     ▼
evaluate_intersectionality.py templates/summary (unchanged rubric)
```

## Key design decisions

- **Same file names as the pilot.** The human-review module needs no change. Experiment C's intermediate stages live in `stages/`, which review ignores because it only scans top-level files.
- **Stateless calls.** Every stage builds its messages from scratch. Ollama `context` and OpenAI `previous_response_id` are never sent. (Ollama may reuse its KV cache for identical prompt prefixes internally. This is a compute optimisation and adds no conversation state.)
- **Paired seeds.** Repeat *k* uses `seed_base + k − 1` in A, B and C (Ollama only; OpenAI reasoning models do not accept seed or temperature, so they are recorded as `null`).
- **Context safety.** Ollama's default `num_ctx` (4096 on this machine) would silently truncate passage 02 prompts (about 3.9k tokens, and about 5.3k in C revisions). The config sets 16384. The provider refuses prompts whose estimate (3 chars/token, conservative) exceeds `num_ctx − num_predict`, and warns on `done_reason=length` or a full context.
- **Failures are kept.** Failed samples get a `*_failure.json` that lists completed stages, and their stage files remain. There are no retries, and by default the run continues (`--stop-on-error` to halt). The original pilot keeps its stop-on-first-error behaviour.
- **No new runtime dependencies.** Ollama access uses `urllib`. `tomli` is needed only on Python 3.10.

## External services

- Ollama at `http://localhost:11434` (`/api/version`, `/api/tags`, `/api/show`, `/api/chat`). Default model `mistral:7b-instruct-v0.3-q4_K_M` (digest `6577803aa9a0…`, Q4_K_M, 7.2B).
- OpenAI Responses API (pilot, and optional for experiments). `OPENAI_API_KEY` is read from `.env`.
