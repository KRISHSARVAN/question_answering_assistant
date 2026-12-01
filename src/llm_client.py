"""Local LLM client for Ollama (OpenAI-compatible /v1 and native /api/chat)."""

from __future__ import annotations

import os
import time
from typing import Dict, List, Tuple

import requests


class LLMClient:
    """Minimal HTTP client targeting Ollama via LLM_BASE_URL and LLM_MODEL."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 180,
    ) -> None:
        raw_url = (base_url or os.environ.get("LLM_BASE_URL") or "http://localhost:11434").strip()
        self.base_url = raw_url.rstrip("/")
        self.model = (model or os.environ.get("LLM_MODEL") or "").strip()
        if not self.model:
            raise ValueError(
                "LLM_MODEL environment variable is not set. "
                'Set it before running, e.g. in PowerShell: $env:LLM_MODEL = "gemma3:4b"'
            )
        self.timeout = timeout
        self.session = requests.Session()

    def check_model_available(self) -> None:
        """Fast preflight check for Ollama servers so missing models fail before indexing."""
        root_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            resp = self.session.get(f"{root_url}/api/tags", timeout=5)
            if resp.status_code != 200:
                return
            models = resp.json().get("models", [])
            names = [m.get("name", "") for m in models if isinstance(m, dict)]
            if not names:
                return
            candidates = {self.model, f"{self.model}:latest"}
            if not any(n in candidates for n in names):
                installed = ", ".join(names)
                raise ValueError(
                    f"Model '{self.model}' is not installed in Ollama ({root_url}). "
                    f"Installed models: {installed}. "
                    f"Run 'ollama pull {self.model}' or set $env:LLM_MODEL to an installed model."
                )
        except ValueError:
            raise
        except Exception:
            # Non-Ollama OpenAI-compatible servers may not expose /api/tags
            return

    def _raise_with_body(self, resp: requests.Response) -> None:
        detail = ""
        try:
            err = resp.json().get("error")
            if isinstance(err, dict):
                detail = err.get("message") or str(err)
            elif err:
                detail = str(err)
        except Exception:
            detail = resp.text.strip()[:200]
        msg = f"HTTP {resp.status_code} from {resp.url}"
        if detail:
            msg = f"{msg}: {detail}"
        raise requests.HTTPError(msg, response=resp)

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> Tuple[str, float]:
        """Send chat messages to the configured local model and return (text, seconds)."""
        t0 = time.perf_counter()

        # Normalize base URL to root vs /v1
        if self.base_url.endswith("/v1"):
            openai_url = f"{self.base_url}/chat/completions"
            ollama_url = f"{self.base_url[:-3]}/api/chat"
        else:
            openai_url = f"{self.base_url}/v1/chat/completions"
            ollama_url = f"{self.base_url}/api/chat"

        payload_openai = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 380,
            "stream": False,
        }

        try:
            resp = self.session.post(openai_url, json=payload_openai, timeout=self.timeout)
            if resp.status_code == 404:
                # Distinguish missing model vs missing /v1 endpoint
                body = resp.text.lower()
                if "model" in body and "not found" in body:
                    self._raise_with_body(resp)
                raise requests.HTTPError("404 on /v1/chat/completions", response=resp)
            if not resp.ok:
                self._raise_with_body(resp)
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return content, time.perf_counter() - t0
        except requests.HTTPError as exc:
            if exc.response is not None and (
                exc.response.status_code != 404
                or ("model" in exc.response.text.lower() and "not found" in exc.response.text.lower())
            ):
                raise
            # Fallback to Ollama native /api/chat
            payload_ollama = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": 380},
            }
            resp2 = self.session.post(ollama_url, json=payload_ollama, timeout=self.timeout)
            if not resp2.ok:
                self._raise_with_body(resp2)
            data2 = resp2.json()
            content = data2["message"]["content"]
            return content, time.perf_counter() - t0
