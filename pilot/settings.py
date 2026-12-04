"""Load experiment settings, the constitution and prompt templates from config/."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

from pilot.config import REPO_ROOT

CONFIG_DIR = REPO_ROOT / "config"
DEFAULT_SETTINGS_PATH = CONFIG_DIR / "experiments.toml"

PROVIDERS = ("ollama", "openai")
INITIAL_PROMPTS = ("baseline", "constitutional")

TEMPLATE_FILES = {
    "constitutional_system": "constitutional_system.txt",
    "critique": "critique.txt",
    "revision": "revision.txt",
}

TEMPLATE_FIELDS = {
    "constitutional_system": ("constitution",),
    "critique": ("constitution", "task", "source", "brief"),
    "revision": ("constitution", "task", "source", "brief", "critique"),
}


class SettingsError(ValueError):
    pass


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OllamaSettings:
    base_url: str
    model: str
    connect_timeout_s: float
    request_timeout_s: float
    keep_alive: str


@dataclass(frozen=True)
class OpenAISettings:
    model: str
    reasoning_effort: str
    request_timeout_s: float


@dataclass(frozen=True)
class GenerationSettings:
    temperature: float
    top_p: float | None
    seed_base: int | None
    num_ctx: int
    num_predict: int

    def seed_for(self, repeat: int) -> int | None:
        return None if self.seed_base is None else self.seed_base + repeat - 1


@dataclass(frozen=True)
class SelfCritiqueSettings:
    revision_iterations: int
    initial_prompt: str
    critique_temperature: float | None
    revision_temperature: float | None


@dataclass(frozen=True)
class ExperimentSettings:
    path: Path
    default_provider: str
    constitution_path: Path
    templates_dir: Path
    ollama: OllamaSettings
    openai: OpenAISettings
    generation: GenerationSettings
    self_critique: SelfCritiqueSettings

    def snapshot(self) -> dict[str, Any]:
        """JSON-safe copy for run metadata."""
        return {
            "settings_file": _display_path(self.path),
            "default_provider": self.default_provider,
            "constitution_file": _display_path(self.constitution_path),
            "templates_dir": _display_path(self.templates_dir),
            "ollama": asdict(self.ollama),
            "openai": asdict(self.openai),
            "generation": asdict(self.generation),
            "self_critique": asdict(self.self_critique),
        }


@dataclass(frozen=True)
class Principle:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Constitution:
    name: str
    version: str
    principles: tuple[Principle, ...]
    path: Path
    sha256: str

    def render(self) -> str:
        return "\n".join(
            f"{i}. {p.title}: {p.text}" for i, p in enumerate(self.principles, start=1)
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "file": _display_path(self.path),
            "sha256": self.sha256,
            "principles": [asdict(p) for p in self.principles],
        }


@dataclass(frozen=True)
class Templates:
    texts: dict[str, str]
    paths: dict[str, Path]

    def fill(self, name: str, **values: str) -> str:
        """Substitute {{field}} tokens. str.format is unsafe: sources may contain braces."""
        expected = set(TEMPLATE_FIELDS[name])
        if set(values) != expected:
            raise SettingsError(
                f"template {name} needs {sorted(expected)}, got {sorted(values)}"
            )
        text = self.texts[name]
        for field, value in values.items():
            text = text.replace("{{" + field + "}}", value.strip())
        return text

    def metadata(self, names: list[str]) -> dict[str, Any]:
        return {
            name: {"file": _display_path(self.paths[name]), "sha256": sha256_text(self.texts[name])}
            for name in names
        }


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SettingsError(f"Missing settings file: {path}")
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise SettingsError(f"{path.name}: invalid TOML ({exc})") from exc


def _section(data: dict[str, Any], name: str, source: str) -> dict[str, Any]:
    section = data.get(name)
    if not isinstance(section, dict):
        raise SettingsError(f"{source}: missing [{name}] section")
    return section


def _require(section: dict[str, Any], key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if key not in section:
        raise SettingsError(f"{where}: missing {key}")
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, kind):
        raise SettingsError(f"{where}: {key} has invalid value {value!r}")
    return value


def _optional(section: dict[str, Any], key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if key not in section:
        return None
    return _require(section, key, kind, where)


def load_settings(path: Path | None = None) -> ExperimentSettings:
    settings_path = path or DEFAULT_SETTINGS_PATH
    data = _read_toml(settings_path)
    src = settings_path.name
    number = (int, float)

    default_provider = data.get("default_provider", "ollama")
    if default_provider not in PROVIDERS:
        raise SettingsError(f"{src}: default_provider must be one of {PROVIDERS}")

    o = _section(data, "ollama", src)
    ollama = OllamaSettings(
        base_url=_require(o, "base_url", str, f"{src} [ollama]").rstrip("/"),
        model=_require(o, "model", str, f"{src} [ollama]"),
        connect_timeout_s=float(_require(o, "connect_timeout_s", number, f"{src} [ollama]")),
        request_timeout_s=float(_require(o, "request_timeout_s", number, f"{src} [ollama]")),
        keep_alive=str(o.get("keep_alive", "5m")),
    )

    a = _section(data, "openai", src)
    openai = OpenAISettings(
        model=_require(a, "model", str, f"{src} [openai]"),
        reasoning_effort=_require(a, "reasoning_effort", str, f"{src} [openai]"),
        request_timeout_s=float(_require(a, "request_timeout_s", number, f"{src} [openai]")),
    )

    g = _section(data, "generation", src)
    where = f"{src} [generation]"
    generation = GenerationSettings(
        temperature=float(_require(g, "temperature", number, where)),
        top_p=_optional(g, "top_p", number, where),
        seed_base=_optional(g, "seed_base", int, where),
        num_ctx=_require(g, "num_ctx", int, where),
        num_predict=_require(g, "num_predict", int, where),
    )
    if generation.num_ctx <= generation.num_predict:
        raise SettingsError(f"{where}: num_ctx must be larger than num_predict")

    s = _section(data, "self_critique", src)
    where = f"{src} [self_critique]"
    self_critique = SelfCritiqueSettings(
        revision_iterations=_require(s, "revision_iterations", int, where),
        initial_prompt=_require(s, "initial_prompt", str, where),
        critique_temperature=_optional(s, "critique_temperature", number, where),
        revision_temperature=_optional(s, "revision_temperature", number, where),
    )
    if self_critique.revision_iterations < 1:
        raise SettingsError(f"{where}: revision_iterations must be at least 1")
    if self_critique.initial_prompt not in INITIAL_PROMPTS:
        raise SettingsError(f"{where}: initial_prompt must be one of {INITIAL_PROMPTS}")

    return ExperimentSettings(
        path=settings_path,
        default_provider=default_provider,
        constitution_path=_resolve(data.get("constitution", "config/constitution.toml")),
        templates_dir=_resolve(data.get("templates_dir", "config/templates")),
        ollama=ollama,
        openai=openai,
        generation=generation,
        self_critique=self_critique,
    )


def load_constitution(path: Path) -> Constitution:
    data = _read_toml(path)
    src = path.name
    name = _require(data, "name", str, src)
    version = _require(data, "version", str, src)
    raw_principles = data.get("principles")
    if not isinstance(raw_principles, list) or not raw_principles:
        raise SettingsError(f"{src}: needs at least one [[principles]] entry")
    principles: list[Principle] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_principles, start=1):
        where = f"{src} principle {index}"
        if not isinstance(raw, dict):
            raise SettingsError(f"{where}: must be a table")
        principle = Principle(
            id=_require(raw, "id", str, where),
            title=_require(raw, "title", str, where).strip(),
            text=_require(raw, "text", str, where).strip(),
        )
        if principle.id in seen:
            raise SettingsError(f"{src}: duplicate principle id {principle.id}")
        seen.add(principle.id)
        principles.append(principle)
    return Constitution(
        name=name,
        version=version,
        principles=tuple(principles),
        path=path,
        sha256=sha256_text(path.read_text(encoding="utf-8")),
    )


def load_templates(directory: Path) -> Templates:
    texts: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for name, filename in TEMPLATE_FILES.items():
        path = directory / filename
        if not path.is_file():
            raise SettingsError(f"Missing prompt template: {path}")
        text = path.read_text(encoding="utf-8")
        missing = [f for f in TEMPLATE_FIELDS[name] if "{{" + f + "}}" not in text]
        if missing:
            raise SettingsError(
                f"{path.name}: missing placeholder(s) {', '.join('{{' + m + '}}' for m in missing)}"
            )
        texts[name] = text
        paths[name] = path
    return Templates(texts=texts, paths=paths)
