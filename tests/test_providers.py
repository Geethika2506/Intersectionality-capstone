import io
import json
import socket
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from pilot.providers import (
    OllamaProvider,
    OpenAIProvider,
    ProviderConfigError,
    ProviderConnectionError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from pilot.settings import GenerationSettings, OllamaSettings, OpenAISettings

OLLAMA = OllamaSettings(
    base_url="http://localhost:11434",
    model="mistral:7b-instruct-v0.3-q4_K_M",
    connect_timeout_s=5,
    request_timeout_s=60,
    keep_alive="5m",
)
GEN = GenerationSettings(temperature=0.7, top_p=0.9, seed_base=2026, num_ctx=8192, num_predict=1000)


class FakeHTTPResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _respond(routes: dict):
    sent: list[tuple[str, dict | None, float]] = []

    def urlopen(request, timeout):
        path = request.full_url.replace(OLLAMA.base_url, "")
        body = json.loads(request.data) if request.data else None
        sent.append((path, body, timeout))
        result = routes[path]
        if isinstance(result, Exception):
            raise result
        return FakeHTTPResponse(json.dumps(result).encode())

    return urlopen, sent


CHAT_OK = {
    "model": OLLAMA.model,
    "message": {"role": "assistant", "content": "A brief."},
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 50,
    "eval_count": 10,
}


def test_generate_sends_stateless_chat_with_options():
    urlopen, sent = _respond({"/api/chat": CHAT_OK})
    provider = OllamaProvider(OLLAMA, GEN)
    with patch("urllib.request.urlopen", urlopen):
        result = provider.generate([{"role": "user", "content": "Hi"}], temperature=None, seed=2027)
    path, body, timeout = sent[0]
    assert path == "/api/chat"
    assert timeout == 60
    assert body["stream"] is False
    assert "context" not in body
    assert body["messages"] == [{"role": "user", "content": "Hi"}]
    assert body["options"] == {
        "temperature": 0.7, "top_p": 0.9, "seed": 2027, "num_ctx": 8192, "num_predict": 1000
    }
    assert result.text == "A brief."
    assert result.input_tokens == 50 and result.output_tokens == 10
    assert result.warnings == []


def test_generate_flags_length_stop():
    urlopen, _ = _respond({"/api/chat": {**CHAT_OK, "done_reason": "length"}})
    with patch("urllib.request.urlopen", urlopen):
        result = OllamaProvider(OLLAMA, GEN).generate(
            [{"role": "user", "content": "Hi"}], temperature=0.2, seed=None
        )
    assert any("num_predict" in w for w in result.warnings)
    assert "seed" not in result.sent_options and result.sent_options["temperature"] == 0.2


def test_generate_refuses_prompt_that_cannot_fit_context():
    provider = OllamaProvider(OLLAMA, GEN)
    with pytest.raises(ProviderConfigError, match="num_ctx"):
        provider.generate([{"role": "user", "content": "x" * 100_000}], temperature=None, seed=None)


def test_connection_refused_is_clear():
    err = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
    urlopen, _ = _respond({"/api/version": err})
    with patch("urllib.request.urlopen", urlopen), pytest.raises(ProviderConnectionError, match="ollama serve"):
        OllamaProvider(OLLAMA, GEN).check()


def test_timeout_is_reported():
    urlopen, _ = _respond({"/api/chat": socket.timeout("timed out")})
    with patch("urllib.request.urlopen", urlopen), pytest.raises(ProviderTimeoutError):
        OllamaProvider(OLLAMA, GEN).generate([{"role": "user", "content": "Hi"}], temperature=None, seed=None)


def test_http_404_suggests_pull():
    err = urllib.error.HTTPError(
        "http://localhost:11434/api/chat", 404, "Not Found", {},
        io.BytesIO(b'{"error":"model \\"x\\" not found, try pulling it first"}'),
    )
    urlopen, _ = _respond({"/api/chat": err})
    with patch("urllib.request.urlopen", urlopen), pytest.raises(ProviderResponseError, match="ollama pull"):
        OllamaProvider(OLLAMA, GEN).generate([{"role": "user", "content": "Hi"}], temperature=None, seed=None)


def test_check_requires_downloaded_model_and_records_digest():
    routes = {
        "/api/version": {"version": "0.20.2"},
        "/api/tags": {"models": [{"name": "llama3:latest", "digest": "abc"}]},
    }
    urlopen, _ = _respond(routes)
    with patch("urllib.request.urlopen", urlopen), pytest.raises(ProviderConfigError, match="ollama pull"):
        OllamaProvider(OLLAMA, GEN).check()

    routes["/api/tags"] = {"models": [{"name": OLLAMA.model, "digest": "d1", "details": {"quantization_level": "Q4_K_M"}}]}
    routes["/api/show"] = {"parameters": "stop [INST]"}
    urlopen, sent = _respond(routes)
    with patch("urllib.request.urlopen", urlopen):
        info = OllamaProvider(OLLAMA, GEN).check()
    assert info["digest"] == "d1" and info["ollama_version"] == "0.20.2"
    assert info["details"]["quantization_level"] == "Q4_K_M"
    assert all(timeout == 5 for _, _, timeout in sent)


def test_openai_provider_maps_system_to_instructions_without_sampling_params():
    client = MagicMock()
    response = MagicMock()
    response.model_dump.return_value = {"id": "r1"}
    response.id = "r1"
    response.model = "gpt-6.1-sol"
    response.output_text = "Brief"
    response.usage = None
    client.responses.create.return_value = response
    provider = OpenAIProvider(OpenAISettings("gpt-6.1-sol", "medium", 60), client=client)
    result = provider.generate(
        [{"role": "system", "content": "Principles"}, {"role": "user", "content": "Task"}],
        temperature=None, seed=None,
    )
    kwargs = client.responses.create.call_args.kwargs
    assert kwargs == {
        "model": "gpt-6.1-sol",
        "input": "Task",
        "reasoning": {"effort": "medium"},
        "instructions": "Principles",
    }
    assert result.text == "Brief" and result.response_id == "r1"
