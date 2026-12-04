"""Model providers for run_experiment.py: local Ollama (Mistral) and OpenAI (GPT).

Every generate() call is a standalone request built only from the messages passed in.
No conversation state, Ollama `context` tokens or previous response IDs are reused.
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from pilot.settings import GenerationSettings, OllamaSettings, OpenAISettings
from pilot.storage import extract_output_text, extract_response_fields, utc_now_iso

# Conservative characters-per-token estimate used to refuse prompts that cannot fit num_ctx.
CHARS_PER_TOKEN_ESTIMATE = 3.0


class ProviderError(RuntimeError):
    """Base class for provider failures; message is meant for the user."""


class ProviderConnectionError(ProviderError):
    pass


class ProviderTimeoutError(ProviderError):
    pass


class ProviderResponseError(ProviderError):
    pass


class ProviderConfigError(ProviderError):
    pass


@dataclass
class GenerationResult:
    text: str
    requested_model: str
    returned_model: str | None
    response_id: str | None
    started_at: str
    finished_at: str
    duration_s: float
    input_tokens: int | None
    output_tokens: int | None
    finish_reason: str | None
    sent_options: dict[str, Any]
    raw: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


class Provider(Protocol):
    name: str
    model: str

    def check(self) -> dict[str, Any]: ...

    def generate(
        self, messages: list[dict[str, str]], *, temperature: float | None, seed: int | None
    ) -> GenerationResult: ...

    def describe(self) -> dict[str, Any]: ...


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN_ESTIMATE) + 1


def _normalize_model_name(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


class OllamaProvider:
    """Local inference through the Ollama HTTP API (no API key, no external network)."""

    name = "ollama"

    def __init__(self, settings: OllamaSettings, generation: GenerationSettings):
        self.settings = settings
        self.generation = generation
        self.model = settings.model
        self._model_info: dict[str, Any] | None = None

    def _call(self, method: str, path: str, payload: dict | None, timeout: float) -> dict[str, Any]:
        url = f"{self.settings.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            url, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except (json.JSONDecodeError, AttributeError):
                pass
            hint = ""
            if exc.code == 404 and "not found" in str(detail).lower():
                hint = f" Download it with: ollama pull {self.model}"
            raise ProviderResponseError(
                f"Ollama returned HTTP {exc.code} for {path}: {detail}.{hint}"
            ) from exc
        except (socket.timeout, TimeoutError) as exc:
            raise ProviderTimeoutError(
                f"Ollama did not answer {path} within {timeout:g}s. "
                "Increase the timeout in config/experiments.toml if the model is still loading."
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise ProviderTimeoutError(
                    f"Ollama did not answer {path} within {timeout:g}s."
                ) from exc
            raise ProviderConnectionError(
                f"Cannot reach Ollama at {self.settings.base_url} ({exc.reason}). "
                "Start it with `brew services start ollama` or `ollama serve`."
            ) from exc
        except ConnectionError as exc:
            raise ProviderConnectionError(
                f"Connection to Ollama at {self.settings.base_url} failed ({exc})."
            ) from exc
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ProviderResponseError(f"Ollama returned invalid JSON for {path}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ProviderResponseError(f"Ollama returned unexpected JSON for {path}")
        return parsed

    def check(self) -> dict[str, Any]:
        """Verify the server is reachable and the configured model is downloaded."""
        timeout = self.settings.connect_timeout_s
        version = self._call("GET", "/api/version", None, timeout).get("version")
        tags = self._call("GET", "/api/tags", None, timeout).get("models") or []
        wanted = _normalize_model_name(self.model)
        entry = next(
            (m for m in tags if _normalize_model_name(m.get("name") or m.get("model") or "") == wanted),
            None,
        )
        if entry is None:
            available = ", ".join(sorted(m.get("name", "?") for m in tags)) or "none"
            raise ProviderConfigError(
                f"Model {self.model} is not downloaded in Ollama (available: {available}). "
                f"Download it with: ollama pull {self.model}"
            )
        show = self._call("POST", "/api/show", {"model": self.model}, timeout)
        self._model_info = {
            "ollama_version": version,
            "model": entry.get("name"),
            "digest": entry.get("digest"),
            "size_bytes": entry.get("size"),
            "modified_at": entry.get("modified_at"),
            "details": entry.get("details") or show.get("details"),
            "modelfile_parameters": show.get("parameters"),
        }
        return self._model_info

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "base_url": self.settings.base_url,
            "requested_model": self.model,
            "model_info": self._model_info,
            "connect_timeout_s": self.settings.connect_timeout_s,
            "request_timeout_s": self.settings.request_timeout_s,
            "keep_alive": self.settings.keep_alive,
        }

    def options(self, *, temperature: float | None, seed: int | None) -> dict[str, Any]:
        g = self.generation
        opts: dict[str, Any] = {
            "temperature": g.temperature if temperature is None else temperature,
            "num_ctx": g.num_ctx,
            "num_predict": g.num_predict,
        }
        if g.top_p is not None:
            opts["top_p"] = g.top_p
        if seed is not None:
            opts["seed"] = seed
        return opts

    def generate(
        self, messages: list[dict[str, str]], *, temperature: float | None, seed: int | None
    ) -> GenerationResult:
        prompt_chars = sum(len(m["content"]) for m in messages)
        estimated = estimate_tokens("".join(m["content"] for m in messages))
        limit = self.generation.num_ctx - self.generation.num_predict
        if estimated > limit:
            raise ProviderConfigError(
                f"Prompt (~{estimated} tokens, {prompt_chars} chars) may not fit "
                f"num_ctx={self.generation.num_ctx} minus num_predict={self.generation.num_predict}. "
                "Increase num_ctx in config/experiments.toml so the source is not truncated."
            )
        options = self.options(temperature=temperature, seed=seed)
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
            "keep_alive": self.settings.keep_alive,
        }
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        raw = self._call("POST", "/api/chat", payload, self.settings.request_timeout_s)
        duration = time.perf_counter() - t0
        if raw.get("error"):
            raise ProviderResponseError(f"Ollama error: {raw['error']}")
        message = raw.get("message") or {}
        text = message.get("content")
        if not isinstance(text, str):
            raise ProviderResponseError("Ollama response has no message content")

        warnings: list[str] = []
        prompt_tokens = raw.get("prompt_eval_count")
        output_tokens = raw.get("eval_count")
        if raw.get("done_reason") == "length":
            warnings.append(
                f"output stopped at num_predict={self.generation.num_predict} tokens (done_reason=length)"
            )
        if isinstance(prompt_tokens, int) and prompt_tokens + (output_tokens or 0) >= self.generation.num_ctx:
            warnings.append(f"context window num_ctx={self.generation.num_ctx} was reached")
        if not text.strip():
            warnings.append("model returned empty text")

        return GenerationResult(
            text=text,
            requested_model=self.model,
            returned_model=raw.get("model"),
            response_id=None,
            started_at=started_at,
            finished_at=utc_now_iso(),
            duration_s=round(duration, 3),
            input_tokens=prompt_tokens,
            output_tokens=output_tokens,
            finish_reason=raw.get("done_reason"),
            sent_options=options,
            raw=raw,
            warnings=warnings,
        )


class OpenAIProvider:
    """GPT through the OpenAI Responses API, matching the original pilot call shape."""

    name = "openai"

    def __init__(self, settings: OpenAISettings, client: Any = None):
        self.settings = settings
        self.model = settings.model
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(timeout=self.settings.request_timeout_s)
        return self._client

    def check(self) -> dict[str, Any]:
        if self._client is None and not os.environ.get("OPENAI_API_KEY"):
            raise ProviderConfigError("OPENAI_API_KEY is not set (add it to .env).")
        return {"model": self.model, "reasoning_effort": self.settings.reasoning_effort}

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "requested_model": self.model,
            "reasoning_effort": self.settings.reasoning_effort,
            "request_timeout_s": self.settings.request_timeout_s,
        }

    def generate(
        self, messages: list[dict[str, str]], *, temperature: float | None, seed: int | None
    ) -> GenerationResult:
        # Reasoning models do not accept temperature or seed; they are recorded as not sent.
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n\n".join(m["content"] for m in messages if m["role"] == "user")
        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": user,
            "reasoning": {"effort": self.settings.reasoning_effort},
        }
        if system:
            kwargs["instructions"] = system
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        try:
            response = self._get_client().responses.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 — SDK raises many error types
            raise ProviderResponseError(f"OpenAI request failed: {exc}") from exc
        duration = time.perf_counter() - t0
        raw = response.model_dump(mode="json") if hasattr(response, "model_dump") else dict(response)
        response_id, returned_model, usage = extract_response_fields(response)
        text = extract_output_text(response)
        return GenerationResult(
            text=text,
            requested_model=self.model,
            returned_model=returned_model,
            response_id=response_id,
            started_at=started_at,
            finished_at=utc_now_iso(),
            duration_s=round(duration, 3),
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            finish_reason=getattr(response, "status", None),
            sent_options={k: v for k, v in kwargs.items() if k not in ("input", "instructions")},
            raw=raw,
            warnings=[] if text.strip() else ["model returned empty text"],
        )


def make_provider(name: str, settings: Any, openai_client: Any = None) -> Provider:
    if name == "ollama":
        return OllamaProvider(settings.ollama, settings.generation)
    if name == "openai":
        return OpenAIProvider(settings.openai, client=openai_client)
    raise ProviderConfigError(f"Unknown provider {name!r} (use ollama or openai)")
