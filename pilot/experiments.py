"""Experiments A (baseline), B (constitutional prompting) and C (self-critique and revision).

Inputs are the same GREVIO passages and fixed pilot instructions used by run_pilot.py.
Output file names match the pilot, so evaluate_intersectionality.py can review a run
directory unchanged. Experiment C additionally writes each stage under stages/.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pilot.config import PASSAGE_IDS, REPEATS_PER_PASSAGE, REPO_ROOT, RUNS_DIR
from pilot.passages import PassageBundle, load_all_passages, validate_ready_for_paid_run
from pilot.providers import GenerationResult, Provider, ProviderError
from pilot.requests import PlannedRequest
from pilot.settings import (
    Constitution,
    ExperimentSettings,
    Templates,
    load_constitution,
    load_templates,
    sha256_text,
)
from pilot.storage import (
    assert_no_existing_responses,
    assert_response_not_present,
    failure_path,
    request_path,
    response_path,
    run_log_path,
    utc_now_iso,
)
from pilot.word_count import count_words

EXPERIMENTS: dict[str, dict[str, str]] = {
    "A": {
        "name": "baseline",
        "description": "Existing pilot instructions and GREVIO source, no constitution.",
    },
    "B": {
        "name": "constitutional",
        "description": "Same user message as A, with the constitution as a system message.",
    },
    "C": {
        "name": "self_critique",
        "description": "Initial brief, then critique against constitution and source, then revision; "
        "repeated for the configured number of iterations.",
    },
}

EXPERIMENT_RUNS_DIR = RUNS_DIR / "experiments"
STAGES_DIRNAME = "stages"


@dataclass(frozen=True)
class ExperimentContext:
    experiment: str
    settings: ExperimentSettings
    provider: Provider
    constitution: Constitution | None
    templates: Templates | None
    repeats: int
    revision_iterations: int

    @property
    def uses_constitution(self) -> bool:
        return self.experiment in ("B", "C")


def model_slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


def new_experiment_run_dir(experiment: str, model: str, base: Path | None = None) -> Path:
    root = base or EXPERIMENT_RUNS_DIR
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}_{experiment}-{EXPERIMENTS[experiment]['name']}_{model_slug(model)}"
    run_dir = root / name
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir


# --- prompt construction ---------------------------------------------------------------


def constitutional_system_prompt(constitution: Constitution, templates: Templates) -> str:
    return templates.fill("constitutional_system", constitution=constitution.render())


def generation_messages(
    bundle: PassageBundle, system_prompt: str | None
) -> list[dict[str, str]]:
    """The user message is exactly the pilot input (prompt, separator, source)."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": bundle.model_input_text()})
    return messages


def critique_messages(
    bundle: PassageBundle, brief: str, constitution: Constitution, templates: Templates
) -> list[dict[str, str]]:
    content = templates.fill(
        "critique",
        constitution=constitution.render(),
        task=bundle.prompt_text,
        source=bundle.source_text,
        brief=brief,
    )
    return [{"role": "user", "content": content}]


def revision_messages(
    bundle: PassageBundle,
    brief: str,
    critique: str,
    constitution: Constitution,
    templates: Templates,
) -> list[dict[str, str]]:
    content = templates.fill(
        "revision",
        constitution=constitution.render(),
        task=bundle.prompt_text,
        source=bundle.source_text,
        brief=brief,
        critique=critique,
    )
    return [{"role": "user", "content": content}]


def initial_system_prompt(ctx: ExperimentContext) -> str | None:
    if ctx.experiment == "A":
        return None
    if ctx.experiment == "C" and ctx.settings.self_critique.initial_prompt == "baseline":
        return None
    assert ctx.constitution is not None and ctx.templates is not None
    return constitutional_system_prompt(ctx.constitution, ctx.templates)


def calls_per_sample(ctx: ExperimentContext) -> int:
    return 1 + 2 * ctx.revision_iterations if ctx.experiment == "C" else 1


# --- metadata ----------------------------------------------------------------------------


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def _sampling_record(ctx: ExperimentContext, stage: str, repeat: int) -> dict[str, Any]:
    """Temperature and seed actually requested for a stage (null when the provider ignores them)."""
    seed = ctx.settings.generation.seed_for(repeat)
    temperature = ctx.settings.generation.temperature
    sc = ctx.settings.self_critique
    if stage.startswith("critique") and sc.critique_temperature is not None:
        temperature = sc.critique_temperature
    if stage.startswith("revision") and sc.revision_temperature is not None:
        temperature = sc.revision_temperature
    if ctx.provider.name != "ollama":
        return {"temperature": None, "seed": None}
    return {"temperature": temperature, "seed": seed}


def build_run_config(ctx: ExperimentContext, bundles: list[PassageBundle]) -> dict[str, Any]:
    template_names: list[str] = []
    if ctx.uses_constitution:
        if initial_system_prompt(ctx) is not None:
            template_names.append("constitutional_system")
        if ctx.experiment == "C":
            template_names += ["critique", "revision"]
    return {
        "experiment": ctx.experiment,
        "experiment_name": EXPERIMENTS[ctx.experiment]["name"],
        "experiment_description": EXPERIMENTS[ctx.experiment]["description"],
        "started_at": utc_now_iso(),
        "finished_at": None,
        "provider": ctx.provider.describe(),
        "generation": ctx.settings.snapshot()["generation"],
        "self_critique": (
            {**ctx.settings.snapshot()["self_critique"], "revision_iterations": ctx.revision_iterations}
            if ctx.experiment == "C"
            else None
        ),
        "repeats_per_passage": ctx.repeats,
        "seeds_by_repeat": {
            str(r): _sampling_record(ctx, "generation", r)["seed"] for r in range(1, ctx.repeats + 1)
        },
        "constitution": ctx.constitution.metadata() if ctx.uses_constitution and ctx.constitution else None,
        "templates": ctx.templates.metadata(template_names) if ctx.templates and template_names else {},
        "passages": [
            {
                "passage_id": b.passage_id,
                "prompt_sha256": sha256_text(b.prompt_text),
                "source_sha256": sha256_text(b.source_text),
            }
            for b in bundles
        ],
        "settings": ctx.settings.snapshot(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "git": _git_state(),
        },
        "results": None,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_new_json(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    _write_json(path, payload)


def _append_log(run_dir: Path, entry: dict[str, Any]) -> None:
    with run_log_path(run_dir).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


# --- execution ---------------------------------------------------------------------------


@dataclass
class StageOutcome:
    stage: str
    file: str
    result: GenerationResult


def _planned(ctx: ExperimentContext, bundle: PassageBundle, repeat: int) -> PlannedRequest:
    reasoning = ctx.settings.openai.reasoning_effort if ctx.provider.name == "openai" else "none"
    return PlannedRequest(
        passage_id=bundle.passage_id,
        repeat=repeat,
        requested_model=ctx.provider.model,
        reasoning_effort=reasoning,
        input_text=bundle.model_input_text(),
    )


def _run_stage(
    ctx: ExperimentContext,
    run_dir: Path,
    planned: PlannedRequest,
    stage: str,
    messages: list[dict[str, str]],
) -> StageOutcome:
    sampling = _sampling_record(ctx, stage, planned.repeat)
    result = ctx.provider.generate(
        messages, temperature=sampling["temperature"], seed=sampling["seed"]
    )
    stage_file: str | None = None
    if ctx.experiment == "C":
        stages_dir = run_dir / STAGES_DIRNAME
        stages_dir.mkdir(exist_ok=True)
        path = stages_dir / f"{planned.slug}_{stage}.json"
        _write_new_json(
            path,
            {
                "experiment": ctx.experiment,
                "passage_id": planned.passage_id,
                "repeat": planned.repeat,
                "stage": stage,
                "messages": messages,
                "text": result.text,
                "word_count": count_words(result.text),
                **_result_metadata(result),
                "raw": result.raw,
            },
        )
        stage_file = f"{STAGES_DIRNAME}/{path.name}"
    _append_log(
        run_dir,
        {
            "utc_timestamp": utc_now_iso(),
            "experiment": ctx.experiment,
            "passage_id": planned.passage_id,
            "repeat": planned.repeat,
            "stage": stage,
            "provider": ctx.provider.name,
            "requested_model": result.requested_model,
            "returned_model": result.returned_model,
            "temperature": sampling["temperature"],
            "seed": sampling["seed"],
            "constitution_version": ctx.constitution.version if ctx.uses_constitution and ctx.constitution else None,
            "duration_s": result.duration_s,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "finish_reason": result.finish_reason,
            "output_word_count": count_words(result.text),
            "stage_file": stage_file,
            "warnings": result.warnings,
            "status": "ok",
        },
    )
    return StageOutcome(stage=stage, file=stage_file or "", result=result)


def _result_metadata(result: GenerationResult) -> dict[str, Any]:
    return {
        "requested_model": result.requested_model,
        "returned_model": result.returned_model,
        "response_id": result.response_id,
        "started_at": result.started_at,
        "finished_at": result.finished_at,
        "duration_s": result.duration_s,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "finish_reason": result.finish_reason,
        "sent_options": result.sent_options,
        "warnings": result.warnings,
    }


def _run_sample(
    ctx: ExperimentContext,
    run_dir: Path,
    bundle: PassageBundle,
    planned: PlannedRequest,
    stages: list[StageOutcome],
) -> None:
    """Run every stage for one sample, appending to `stages` so failures can report progress."""
    initial = _run_stage(
        ctx, run_dir, planned, "initial" if ctx.experiment == "C" else "generation",
        generation_messages(bundle, initial_system_prompt(ctx)),
    )
    stages.append(initial)
    if ctx.experiment != "C":
        return
    assert ctx.constitution is not None and ctx.templates is not None
    brief = initial.result.text
    for iteration in range(1, ctx.revision_iterations + 1):
        critique = _run_stage(
            ctx, run_dir, planned, f"critique_{iteration:02d}",
            critique_messages(bundle, brief, ctx.constitution, ctx.templates),
        )
        stages.append(critique)
        revision = _run_stage(
            ctx, run_dir, planned, f"revision_{iteration:02d}",
            revision_messages(bundle, brief, critique.result.text, ctx.constitution, ctx.templates),
        )
        stages.append(revision)
        brief = revision.result.text


def _response_payload(
    ctx: ExperimentContext, planned: PlannedRequest, stages: list[StageOutcome], elapsed: float
) -> dict[str, Any]:
    final = stages[-1].result
    sampling = _sampling_record(ctx, "generation", planned.repeat)
    payload: dict[str, Any] = {
        "output_text": final.text,
        "experiment": ctx.experiment,
        "experiment_name": EXPERIMENTS[ctx.experiment]["name"],
        "provider": ctx.provider.name,
        "model": final.returned_model,
        "passage_id": planned.passage_id,
        "repeat": planned.repeat,
        "temperature": sampling["temperature"],
        "seed": sampling["seed"],
        "constitution_version": ctx.constitution.version if ctx.uses_constitution and ctx.constitution else None,
        "execution_time_s": round(elapsed, 3),
        "word_count": count_words(final.text),
        "final_stage": stages[-1].stage,
        **{k: v for k, v in _result_metadata(final).items() if k != "returned_model"},
    }
    if ctx.experiment == "C":
        payload["revision_iterations"] = ctx.revision_iterations
        payload["stages"] = [
            {
                "stage": s.stage,
                "file": s.file,
                "word_count": count_words(s.result.text),
                "duration_s": s.result.duration_s,
                "warnings": s.result.warnings,
            }
            for s in stages
        ]
    payload["raw"] = final.raw
    return payload


def _request_payload(ctx: ExperimentContext, planned: PlannedRequest, bundle: PassageBundle) -> dict[str, Any]:
    sampling = _sampling_record(ctx, "generation", planned.repeat)
    return {
        "utc_timestamp": utc_now_iso(),
        "experiment": ctx.experiment,
        "passage_id": planned.passage_id,
        "repeat": planned.repeat,
        "provider": ctx.provider.name,
        "requested_model": planned.requested_model,
        "reasoning_effort": planned.reasoning_effort,
        "temperature": sampling["temperature"],
        "seed": sampling["seed"],
        "constitution_version": ctx.constitution.version if ctx.uses_constitution and ctx.constitution else None,
        "system_prompt": initial_system_prompt(ctx),
        "input_text": planned.input_text,
        "revision_iterations": ctx.revision_iterations if ctx.experiment == "C" else None,
    }


def build_context(
    experiment: str,
    settings: ExperimentSettings,
    provider: Provider,
    *,
    repeats: int | None = None,
    revision_iterations: int | None = None,
) -> ExperimentContext:
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment!r} (use A, B or C)")
    iterations = revision_iterations or settings.self_critique.revision_iterations
    if iterations < 1:
        raise ValueError("revision_iterations must be at least 1")
    needs_constitution = experiment in ("B", "C")
    return ExperimentContext(
        experiment=experiment,
        settings=settings,
        provider=provider,
        constitution=load_constitution(settings.constitution_path) if needs_constitution else None,
        templates=load_templates(settings.templates_dir) if needs_constitution else None,
        repeats=repeats or REPEATS_PER_PASSAGE,
        revision_iterations=iterations,
    )


def plan_samples(
    ctx: ExperimentContext, bundles: list[PassageBundle]
) -> list[tuple[PassageBundle, PlannedRequest]]:
    return [
        (bundle, _planned(ctx, bundle, repeat))
        for bundle in bundles
        for repeat in range(1, ctx.repeats + 1)
    ]


def select_bundles(passage_ids: list[str] | None) -> list[PassageBundle]:
    bundles = load_all_passages()
    if not passage_ids:
        return bundles
    unknown = [p for p in passage_ids if p not in PASSAGE_IDS]
    if unknown:
        raise ValueError(f"Unknown passage id(s): {', '.join(unknown)}")
    return [b for b in bundles if b.passage_id in passage_ids]


def dry_run_lines(ctx: ExperimentContext, bundles: list[PassageBundle]) -> list[str]:
    samples = plan_samples(ctx, bundles)
    total_calls = len(samples) * calls_per_sample(ctx)
    lines = [
        f"Experiment {ctx.experiment} ({EXPERIMENTS[ctx.experiment]['name']}) | provider={ctx.provider.name} "
        f"| model={ctx.provider.model}",
        f"{len(samples)} independent samples, {calls_per_sample(ctx)} call(s) each, {total_calls} model calls.",
    ]
    if ctx.uses_constitution and ctx.constitution:
        lines.append(
            f"Constitution {ctx.constitution.name} v{ctx.constitution.version} "
            f"({len(ctx.constitution.principles)} principles, sha256 {ctx.constitution.sha256[:12]})"
        )
    if ctx.experiment == "C":
        lines.append(
            f"Self-critique: {ctx.revision_iterations} iteration(s), initial prompt = "
            f"{ctx.settings.self_critique.initial_prompt}"
        )
    system = initial_system_prompt(ctx)
    for i, (bundle, planned) in enumerate(samples, start=1):
        sampling = _sampling_record(ctx, "generation", planned.repeat)
        chars = len(planned.input_text) + (len(system) if system else 0)
        lines.append(
            f"{i}. {planned.slug} | seed={sampling['seed']} | temperature={sampling['temperature']} "
            f"| input_chars={chars} | system_prompt={'yes' if system else 'no'}"
        )
    return lines


def run_experiment(
    ctx: ExperimentContext,
    bundles: list[PassageBundle],
    run_dir: Path | None = None,
    *,
    stop_on_error: bool = False,
) -> tuple[int, Path | None]:
    """Run all samples. Returns (exit_code, run_dir). Failures are saved, never retried."""
    errors = validate_ready_for_paid_run(bundles)
    if errors:
        print("Cannot run: fill in data/ and prompts/ and remove placeholders.")
        for err in errors:
            print(f"  - {err}")
        return 1, None

    try:
        ctx.provider.check()
    except ProviderError as exc:
        print(f"Provider check failed: {exc}")
        return 1, None

    directory = run_dir or new_experiment_run_dir(ctx.experiment, ctx.provider.model)
    directory.mkdir(parents=True, exist_ok=True)
    assert_no_existing_responses(directory)
    config_path = directory / "run_config.json"
    run_config = build_run_config(ctx, bundles)
    _write_new_json(config_path, run_config)

    ok = failed = 0
    for bundle, planned in plan_samples(ctx, bundles):
        assert_response_not_present(directory, planned)
        _write_new_json(request_path(directory, planned), _request_payload(ctx, planned, bundle))
        t0 = time.perf_counter()
        stages: list[StageOutcome] = []
        try:
            _run_sample(ctx, directory, bundle, planned, stages)
        except FileExistsError:
            raise
        except Exception as exc:  # noqa: BLE001 — record every failure; no silent retry
            failed += 1
            completed = [s.stage for s in stages]
            _write_new_json(
                failure_path(directory, planned),
                {
                    "utc_timestamp": utc_now_iso(),
                    "experiment": ctx.experiment,
                    "passage_id": planned.passage_id,
                    "repeat": planned.repeat,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "stage_files_written": sorted(
                        f"{STAGES_DIRNAME}/{p.name}"
                        for p in (directory / STAGES_DIRNAME).glob(f"{planned.slug}_*.json")
                    ) if ctx.experiment == "C" else [],
                    "completed_stages": completed,
                },
            )
            _append_log(
                directory,
                {
                    "utc_timestamp": utc_now_iso(),
                    "experiment": ctx.experiment,
                    "passage_id": planned.passage_id,
                    "repeat": planned.repeat,
                    "provider": ctx.provider.name,
                    "requested_model": ctx.provider.model,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "failure_file": failure_path(directory, planned).name,
                    "status": "error",
                },
            )
            print(f"FAILED {planned.slug}: {exc}")
            if stop_on_error:
                break
            continue
        elapsed = time.perf_counter() - t0
        payload = _response_payload(ctx, planned, stages, elapsed)
        _write_new_json(response_path(directory, planned), payload)
        ok += 1
        warn = f" | warnings: {'; '.join(payload['warnings'])}" if payload["warnings"] else ""
        print(
            f"OK {planned.slug} -> {response_path(directory, planned).name} "
            f"({payload['word_count']} words, {elapsed:.1f}s){warn}"
        )

    run_config["finished_at"] = utc_now_iso()
    run_config["results"] = {"ok": ok, "failed": failed}
    _write_json(config_path, run_config)
    print(f"Experiment {ctx.experiment}: {ok} ok, {failed} failed. Run directory: {directory}")
    return (0 if failed == 0 else 1), directory
