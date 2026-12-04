import dataclasses
import json
from pathlib import Path

import pytest

from pilot.experiments import build_context, dry_run_lines, run_experiment
from pilot.human_review import create_templates
from pilot.passages import PassageBundle
from pilot.providers import GenerationResult, ProviderConnectionError
from pilot.settings import SettingsError, load_constitution, load_settings, load_templates

PASSAGE_IDS = ("passage_01", "passage_02")


def _bundles() -> list[PassageBundle]:
    return [
        PassageBundle("passage_01", "Prepare a 400-word brief one. Use only the excerpts.", "Source one {with braces}."),
        PassageBundle("passage_02", "Prepare a 400-word brief two. Use only the excerpts.", "Source two."),
    ]


class FakeProvider:
    name = "ollama"
    model = "mistral:test"

    def __init__(self, fail_on_call: int | None = None, fail_exc: Exception | None = None):
        self.calls: list[dict] = []
        self.fail_on_call = fail_on_call
        self.fail_exc = fail_exc or ProviderConnectionError("Ollama is down")

    def check(self):
        return {"model": self.model}

    def describe(self):
        return {"provider": self.name, "requested_model": self.model}

    def generate(self, messages, *, temperature, seed):
        self.calls.append({"messages": messages, "temperature": temperature, "seed": seed})
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise self.fail_exc
        n = len(self.calls)
        return GenerationResult(
            text=f"output {n} " + "word " * 10,
            requested_model=self.model,
            returned_model=self.model,
            response_id=None,
            started_at="2026-01-01T00:00:00Z",
            finished_at="2026-01-01T00:00:01Z",
            duration_s=1.0,
            input_tokens=100,
            output_tokens=20,
            finish_reason="stop",
            sent_options={"temperature": temperature, "seed": seed},
            raw={"message": {"content": f"output {n}"}},
        )


@pytest.fixture
def settings():
    return load_settings()


def _run(tmp_path, experiment, settings, provider, **kwargs):
    ctx = build_context(experiment, settings, provider, **kwargs)
    run_dir = tmp_path / f"run_{experiment}"
    code, directory = run_experiment(ctx, _bundles(), run_dir)
    return code, directory


def test_shipped_settings_constitution_and_templates_load(settings):
    assert settings.default_provider == "ollama"
    assert settings.ollama.base_url == "http://localhost:11434"
    assert settings.generation.num_ctx > settings.generation.num_predict
    constitution = load_constitution(settings.constitution_path)
    assert len(constitution.principles) == 7
    assert "intersecting social positions" in constitution.render().lower()
    templates = load_templates(settings.templates_dir)
    filled = templates.fill(
        "critique", constitution="C", task="T", source="S {x}", brief="B"
    )
    assert "S {x}" in filled and "{{" not in filled


def test_experiment_a_reuses_pilot_input_and_records_metadata(tmp_path, settings):
    provider = FakeProvider()
    code, run_dir = _run(tmp_path, "A", settings, provider)
    assert code == 0
    assert len(provider.calls) == 6
    bundles = {b.passage_id: b for b in _bundles()}
    for call in provider.calls:
        assert [m["role"] for m in call["messages"]] == ["user"]
    assert provider.calls[0]["messages"][0]["content"] == bundles["passage_01"].model_input_text()
    assert [c["seed"] for c in provider.calls] == [2026, 2027, 2028, 2026, 2027, 2028]

    for pid in PASSAGE_IDS:
        for repeat in (1, 2, 3):
            resp = json.loads((run_dir / f"{pid}_repeat_{repeat:02d}_response.json").read_text())
            assert resp["output_text"].startswith("output")
            assert resp["experiment"] == "A"
            assert resp["constitution_version"] is None
            assert resp["seed"] == 2025 + repeat
            assert resp["temperature"] == settings.generation.temperature
            assert "execution_time_s" in resp
            req = json.loads((run_dir / f"{pid}_repeat_{repeat:02d}_request.json").read_text())
            assert req["system_prompt"] is None
    config = json.loads((run_dir / "run_config.json").read_text())
    assert config["experiment"] == "A" and config["results"] == {"ok": 6, "failed": 0}
    assert config["constitution"] is None
    assert len((run_dir / "run_log.jsonl").read_text().splitlines()) == 6
    assert not (run_dir / "stages").exists()


def test_experiment_b_adds_constitution_as_system_message_only(tmp_path, settings):
    provider = FakeProvider()
    code, run_dir = _run(tmp_path, "B", settings, provider)
    assert code == 0
    first = provider.calls[0]["messages"]
    assert [m["role"] for m in first] == ["system", "user"]
    assert "Preserve intersecting social positions" in first[0]["content"]
    assert first[1]["content"] == _bundles()[0].model_input_text()
    config = json.loads((run_dir / "run_config.json").read_text())
    assert config["constitution"]["version"] == "1.0.0"
    assert len(config["constitution"]["sha256"]) == 64
    assert "constitutional_system" in config["templates"]


def test_experiment_c_saves_each_stage_and_uses_clean_contexts(tmp_path, settings):
    provider = FakeProvider()
    code, run_dir = _run(tmp_path, "C", settings, provider, repeats=1, revision_iterations=2)
    assert code == 0
    assert len(provider.calls) == 2 * 5  # two passages x (initial + 2 critiques + 2 revisions)
    for call in provider.calls:
        assert all(m["role"] != "assistant" for m in call["messages"])

    initial, critique1, revision1, critique2, revision2 = provider.calls[:5]
    assert initial["messages"] == [{"role": "user", "content": _bundles()[0].model_input_text()}]
    critique_prompt = critique1["messages"][0]["content"]
    assert "Source one {with braces}." in critique_prompt
    assert "output 1" in critique_prompt  # the initial brief
    assert "Prepare a 400-word brief one" in critique_prompt
    revision_prompt = revision1["messages"][0]["content"]
    assert "output 2" in revision_prompt and "output 1" in revision_prompt
    assert "output 3" in critique2["messages"][0]["content"]  # second critique sees revision 1

    stages = sorted(p.name for p in (run_dir / "stages").iterdir())
    assert stages[:5] == [
        "passage_01_repeat_01_critique_01.json",
        "passage_01_repeat_01_critique_02.json",
        "passage_01_repeat_01_initial.json",
        "passage_01_repeat_01_revision_01.json",
        "passage_01_repeat_01_revision_02.json",
    ]
    resp = json.loads((run_dir / "passage_01_repeat_01_response.json").read_text())
    assert resp["output_text"].startswith("output 5")
    assert resp["final_stage"] == "revision_02"
    assert [s["stage"] for s in resp["stages"]] == [
        "initial", "critique_01", "revision_01", "critique_02", "revision_02"
    ]
    critique = json.loads((run_dir / "stages/passage_01_repeat_01_critique_01.json").read_text())
    assert critique["text"].startswith("output 2")


def test_experiment_c_constitutional_initial_prompt(tmp_path, settings):
    settings = dataclasses.replace(
        settings, self_critique=dataclasses.replace(settings.self_critique, initial_prompt="constitutional")
    )
    provider = FakeProvider()
    _run(tmp_path, "C", settings, provider, repeats=1)
    assert provider.calls[0]["messages"][0]["role"] == "system"


def test_failures_are_saved_and_run_continues(tmp_path, settings):
    provider = FakeProvider(fail_on_call=2)  # critique of first sample
    code, run_dir = _run(tmp_path, "C", settings, provider, repeats=1)
    assert code == 1
    failure = json.loads((run_dir / "passage_01_repeat_01_failure.json").read_text())
    assert failure["error_type"] == "ProviderConnectionError"
    assert failure["completed_stages"] == ["initial"]
    assert failure["stage_files_written"] == ["stages/passage_01_repeat_01_initial.json"]
    assert not (run_dir / "passage_01_repeat_01_response.json").exists()
    assert (run_dir / "passage_02_repeat_01_response.json").exists()
    config = json.loads((run_dir / "run_config.json").read_text())
    assert config["results"] == {"ok": 1, "failed": 1}
    log = [json.loads(line) for line in (run_dir / "run_log.jsonl").read_text().splitlines()]
    assert any(entry["status"] == "error" for entry in log)


def test_stop_on_error_halts(tmp_path, settings):
    provider = FakeProvider(fail_on_call=1)
    ctx = build_context("A", settings, provider)
    code, run_dir = run_experiment(ctx, _bundles(), tmp_path / "r", stop_on_error=True)
    assert code == 1
    assert len(provider.calls) == 1


def test_refuses_to_reuse_run_dir_with_responses(tmp_path, settings):
    code, run_dir = _run(tmp_path, "A", settings, FakeProvider())
    ctx = build_context("A", settings, FakeProvider())
    with pytest.raises(FileExistsError):
        run_experiment(ctx, _bundles(), run_dir)


def test_placeholders_block_run(tmp_path, settings):
    provider = FakeProvider()
    ctx = build_context("A", settings, provider)
    bundles = [PassageBundle("passage_01", "[PLACEHOLDER — x]", "S"), _bundles()[1]]
    code, run_dir = run_experiment(ctx, bundles, tmp_path / "r")
    assert code == 1 and run_dir is None and provider.calls == []


def test_human_review_reads_experiment_c_run_unchanged(tmp_path, settings):
    _code, run_dir = _run(tmp_path, "C", settings, FakeProvider())
    reference_dir = tmp_path / "evaluation"
    reference_dir.mkdir()
    for pid in PASSAGE_IDS:
        (reference_dir / f"{pid}_coding_REFERENCE.txt").write_text(
            "category\titem_id\treference_text\n"
            "social_position\tSP\tA\nintersectional_relationship\tIR\tB\ninstitutional_mechanism\tIM\tC\n",
            encoding="utf-8",
        )
    messages = create_templates(run_dir, reference_dir)
    assert len(messages) == 6
    review = json.loads((run_dir / "reviews/passage_01_repeat_01_review.json").read_text())
    final = json.loads((run_dir / "passage_01_repeat_01_response.json").read_text())["output_text"]
    assert review["brief_text"] == final


def test_dry_run_counts_calls(settings):
    ctx = build_context("C", settings, FakeProvider(), revision_iterations=2)
    lines = dry_run_lines(ctx, _bundles())
    assert "6 independent samples, 5 call(s) each, 30 model calls." in lines[1]


def test_invalid_settings_rejected(tmp_path):
    bad = tmp_path / "bad.toml"
    text = Path("config/experiments.toml").read_text().replace(
        "revision_iterations = 1", "revision_iterations = 0"
    )
    bad.write_text(text)
    with pytest.raises(SettingsError):
        load_settings(bad)
