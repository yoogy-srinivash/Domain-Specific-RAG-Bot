"""Ollama local LLM client wrapper with timeouts, retries, streaming, and health checks."""

from __future__ import annotations

import json
import time
from typing import Iterator, Optional

import httpx

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger("generation.ollama")


class OllamaUnavailableError(RuntimeError):
    """Raised when Ollama cannot be reached or the requested model is unavailable."""


class OllamaClient:
    """Lightweight HTTP client for Ollama supporting sync, streaming, and retries."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
        keep_alive: Optional[str] = None,
    ):
        settings = get_settings()
        self.model = model or settings.ollama_model
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.temperature = temperature if temperature is not None else settings.ollama_temperature
        self.timeout_seconds = timeout_seconds if timeout_seconds is not None else settings.ollama_timeout_seconds
        self.max_retries = max_retries if max_retries is not None else settings.ollama_max_retries
        self.num_ctx = num_ctx if num_ctx is not None else settings.ollama_num_ctx
        self.num_predict = num_predict if num_predict is not None else settings.ollama_num_predict
        self.keep_alive = keep_alive or settings.ollama_keep_alive

    def list_models(self) -> list[str]:
        """Return locally installed Ollama model names, or empty list if unreachable."""
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        except Exception:
            return []

    def is_available(self) -> bool:
        """Check whether the Ollama server responds to /api/tags."""
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False

    def invoke(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """Generate a complete response with bounded retries."""
        target_model = model or self.model
        temp = self.temperature if temperature is None else temperature
        payload = {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": temp,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(f"{self.base_url}/api/generate", json=payload)
                    if resp.status_code == 404:
                        raise OllamaUnavailableError(
                            f"Model '{target_model}' not found in Ollama. Run: ollama pull {target_model}"
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    return str(data.get("response", "")).strip()
            except OllamaUnavailableError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    backoff = 0.5 * (attempt + 1)
                    logger.warning(
                        "Ollama call failed (attempt %d/%d): %s. Retrying in %.1fs",
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                        backoff,
                    )
                    time.sleep(backoff)

        raise OllamaUnavailableError(
            f"Ollama request failed for model '{target_model}' at {self.base_url}: {last_err}"
        ) from last_err

    def stream(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Iterator[str]:
        """Yield generated text tokens incrementally from Ollama."""
        target_model = model or self.model
        temp = self.temperature if temperature is None else temperature
        payload = {
            "model": target_model,
            "prompt": prompt,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": temp,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                with client.stream("POST", f"{self.base_url}/api/generate", json=payload) as resp:
                    if resp.status_code == 404:
                        raise OllamaUnavailableError(
                            f"Model '{target_model}' not found in Ollama. Run: ollama pull {target_model}"
                        )
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        token = chunk.get("response", "")
                        if token:
                            yield token
                        if chunk.get("done"):
                            break
        except OllamaUnavailableError:
            raise
        except Exception as exc:
            raise OllamaUnavailableError(
                f"Ollama streaming failed for model '{target_model}': {exc}"
            ) from exc


def load_llm(model: Optional[str] = None, temperature: Optional[float] = None) -> OllamaClient:
    """Backward-compatible factory returning a configured OllamaClient."""
    return OllamaClient(model=model, temperature=temperature)
