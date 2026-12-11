"""
One small interface over the LLMs a user might bring: local Ollama, or a key for
Gemini, OpenAI-compatible APIs (OpenAI, Groq, OpenRouter...) or Anthropic.
Every provider is asked for a JSON object and returns a dict (or raises LLMError).

Keys are read from arguments or environment variables and are never stored.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """The provider's daily (or other long-window) quota is used up: stop, resume later."""


class HTTPStatusError(LLMError):
    def __init__(self, code: int, body: str):
        super().__init__(f"HTTP {code}: {body[:300]}")
        self.code, self.body = code, body


def load_env(path: Path) -> None:
    """Read KEY=value lines from a .env file into os.environ (existing values win).
    Values are never printed or logged."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def _post(url: str, body: Dict[str, Any], headers: Dict[str, str], timeout: int) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise HTTPStatusError(e.code, e.read().decode("utf-8", "replace")) from e
    except Exception as e:  # timeouts, connection refused
        raise LLMError(str(e)) from e


def parse_json(text: str) -> Dict[str, Any]:
    """Parse a JSON object, tolerating ```json fences or prose around it."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise LLMError("model did not return JSON")
        try:
            out = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise LLMError(f"bad JSON from model: {e}") from e
    if not isinstance(out, dict):
        raise LLMError("model returned JSON that is not an object")
    return out


class LLM:
    name = "llm"
    model = ""

    def json(self, prompt: str, system: str = "", timeout: int = 900) -> Dict[str, Any]:
        raise NotImplementedError

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}"


class OllamaLLM(LLM):
    name = "ollama"

    def __init__(self, model: Optional[str] = None, host: Optional[str] = None, num_ctx: int = 8192):
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.num_ctx = num_ctx
        self.model = model or self._default_model()

    def models(self) -> List[str]:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=3) as r:
                return [m["name"] for m in json.loads(r.read())["models"]]
        except Exception:
            return []

    def _default_model(self) -> str:
        models = self.models()
        if not models:
            raise LLMError(f"Ollama is not reachable at {self.host}, or has no models pulled")
        chat = [m for m in models if not any(k in m for k in ("coder", "embed", "nomic"))]
        return (chat or models)[0]

    def json(self, prompt: str, system: str = "", timeout: int = 900) -> Dict[str, Any]:
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        r = _post(f"{self.host}/api/chat", {
            "model": self.model, "messages": messages, "stream": False, "format": "json",
            "options": {"temperature": 0.1, "num_ctx": self.num_ctx},
        }, {}, timeout)
        return parse_json(r.get("message", {}).get("content", ""))


class GeminiLLM(LLM):
    """Gemini with free-tier pacing: requests are spaced `min_interval` seconds apart
    (GEMINI_MIN_INTERVAL, default 7 s, i.e. under 10 a minute), a 429/503 is retried
    after the delay Google asks for, and an exhausted daily quota raises QuotaExhausted."""
    name = "gemini"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 min_interval: Optional[float] = None, max_retries: int = 4):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise LLMError("set GEMINI_API_KEY in .env (or pass --api-key)")
        self.model = model or os.getenv("GEMINI_MODEL") or "gemini-flash-lite-latest"
        self.min_interval = float(min_interval if min_interval is not None else os.getenv("GEMINI_MIN_INTERVAL", 7))
        self.max_retries = max_retries
        self._last = 0.0

    @staticmethod
    def _retry_delay(body: str) -> float:
        m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body)
        return float(m.group(1)) if m else 0.0

    def _call(self, url: str, body: Dict[str, Any], timeout: int) -> Dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                return _post(url, body, {"x-goog-api-key": self.api_key}, timeout)
            except HTTPStatusError as e:
                if e.code == 429 and re.search(r"PerDay|per day|daily", e.body, re.I):
                    quota = ", ".join(sorted(set(re.findall(r'"quotaId"\s*:\s*"([^"]+)"', e.body)))) or "daily quota"
                    raise QuotaExhausted(f"Gemini quota used up for {self.model} ({quota}). Run again "
                                         "tomorrow or set GEMINI_MODEL to another model; finished "
                                         "repos are kept") from e
                if e.code not in (429, 500, 503) or attempt == self.max_retries:
                    if e.code in (400, 401, 403):
                        raise LLMError(f"Gemini rejected the request (HTTP {e.code}): check the "
                                       "API key and model name") from e
                    raise
                delay = max(self._retry_delay(e.body), 10.0 * (2 ** attempt))
                print(f"    Gemini HTTP {e.code}, waiting {delay:.0f}s and retrying "
                      f"({attempt + 1}/{self.max_retries})", flush=True)
                time.sleep(delay)
        raise LLMError("unreachable")

    def json(self, prompt: str, system: str = "", timeout: int = 300) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        r = self._call(url, body, timeout)
        try:
            text = "".join(p.get("text", "") for p in r["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError) as e:
            raise LLMError(f"unexpected Gemini response: {str(r)[:200]}") from e
        return parse_json(text)


class OpenAICompatLLM(LLM):
    """OpenAI, or any OpenAI-compatible endpoint (Groq, OpenRouter, Together, LM Studio...)."""
    name = "openai"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 base_url: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise LLMError("set OPENAI_API_KEY (or pass --api-key)")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model or "gpt-4o-mini"

    def json(self, prompt: str, system: str = "", timeout: int = 300) -> Dict[str, Any]:
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        r = _post(f"{self.base_url}/chat/completions", {
            "model": self.model, "messages": messages, "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }, {"Authorization": f"Bearer {self.api_key}"}, timeout)
        try:
            return parse_json(r["choices"][0]["message"]["content"])
        except (KeyError, IndexError) as e:
            raise LLMError(f"unexpected response: {str(r)[:200]}") from e


class AnthropicLLM(LLM):
    name = "anthropic"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise LLMError("set ANTHROPIC_API_KEY (or pass --api-key)")
        self.model = model or "claude-haiku-5-5"

    def json(self, prompt: str, system: str = "", timeout: int = 300) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model, "max_tokens": 2048, "temperature": 0.1,
            "messages": [{"role": "user", "content": prompt + "\n\nReply with only the JSON object."}],
        }
        if system:
            body["system"] = system
        r = _post("https://api.anthropic.com/v1/messages", body,
                  {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}, timeout)
        text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        return parse_json(text)


PROVIDERS = {"ollama": OllamaLLM, "gemini": GeminiLLM, "openai": OpenAICompatLLM, "anthropic": AnthropicLLM}


def get_llm(provider: Optional[str] = None, model: Optional[str] = None,
            api_key: Optional[str] = None) -> LLM:
    """Pick a provider: the one asked for, else the first with a key in the
    environment, else local Ollama."""
    if not provider:
        for env, name in (("ANTHROPIC_API_KEY", "anthropic"), ("GEMINI_API_KEY", "gemini"),
                          ("OPENAI_API_KEY", "openai")):
            if os.getenv(env):
                provider = name
                break
        else:
            provider = "ollama"
    cls = PROVIDERS.get(provider)
    if not cls:
        raise LLMError(f"unknown provider {provider!r}; choose from {', '.join(PROVIDERS)}")
    if cls is OllamaLLM:
        return OllamaLLM(model=model)
    return cls(api_key=api_key, model=model)
