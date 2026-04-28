"""
llm.py — LLM backends: Ollama (local free) | Groq (free tier) | HuggingFace (free)
"""

from __future__ import annotations
import os, json, time, requests
from abc import ABC, abstractmethod
from typing import Optional
import config


class BaseLLM(ABC):
    """Interface chuẩn cho mọi LLM backend."""

    @abstractmethod
    def chat(self, messages: list[dict], **kwargs) -> str:
        """Gửi messages, trả về text response."""

    def _log(self, msg: str) -> None:
        if config.VERBOSE:
            print(f"  [LLM] {msg}")


# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA — local, hoàn toàn free
# ─────────────────────────────────────────────────────────────────────────────
class OllamaLLM(BaseLLM):
    """
    Ollama local LLM — free, chạy on-device.
    Cài đặt: https://ollama.com  → ollama pull llama3.2
    """

    def __init__(
        self,
        model:    str = config.OLLAMA_MODEL,
        base_url: str = config.OLLAMA_BASE_URL,
    ) -> None:
        self.model    = model
        self.base_url = base_url.rstrip("/")
        self._check_connection()

    def _check_connection(self) -> None:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if r.status_code == 200:
                models = [m["name"] for m in r.json().get("models", [])]
                self._log(f"Ollama connected. Available: {models}")
            else:
                self._log(f"Ollama reachable but returned {r.status_code}")
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                "Ollama không kết nối được. Chạy: ollama serve  "
                "và đảm bảo model đã pull: ollama pull llama3.2"
            )

    def chat(self, messages: list[dict], **kwargs) -> str:
        payload = {
            "model":  self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", config.TEMPERATURE),
                "num_predict": kwargs.get("max_tokens",  config.MAX_TOKENS),
            },
        }
        r = requests.post(
            f"{self.base_url}/api/chat",
            json    = payload,
            timeout = 300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]


# ─────────────────────────────────────────────────────────────────────────────
# GROQ — free tier (14,400 req/day, 6000 tokens/min)
# ─────────────────────────────────────────────────────────────────────────────
class GroqLLM(BaseLLM):
    """
    Groq Cloud — free tier cực nhanh (inference tốc độ cao).
    Đăng ký: https://console.groq.com  → tạo API key miễn phí.
    Set: export GROQ_API_KEY=gsk_xxxx
    """

    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        model:   str = config.GROQ_MODEL,
        api_key: str = "",
    ) -> None:
        self.model   = model
        self.api_key = api_key or os.getenv("GROQ_API_KEY", config.GROQ_API_KEY)
        if not self.api_key:
            raise ValueError(
                "Groq API key chưa set. "
                "export GROQ_API_KEY=<key> hoặc set config.GROQ_API_KEY"
            )
        self._log(f"Groq backend: {self.model}")

    def chat(self, messages: list[dict], **kwargs) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
        }
        payload = {
            "model":       self.model,
            "messages":    messages,
            "temperature": kwargs.get("temperature", config.TEMPERATURE),
            "max_tokens":  kwargs.get("max_tokens",  config.MAX_TOKENS),
        }
        for attempt in range(3):
            try:
                r = requests.post(self.API_URL, headers=headers, json=payload, timeout=120)
                if r.status_code == 429:   # rate limit
                    wait = 60 if attempt == 0 else 120
                    self._log(f"Rate limit, chờ {wait}s...")
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except requests.exceptions.RequestException as e:
                if attempt == 2:
                    raise
                time.sleep(5)
        raise RuntimeError("Groq request thất bại sau 3 lần thử.")


# ─────────────────────────────────────────────────────────────────────────────
# HUGGINGFACE — free Inference API
# ─────────────────────────────────────────────────────────────────────────────
class HuggingFaceLLM(BaseLLM):
    """
    HuggingFace Inference API — free tier.
    Đăng ký: https://huggingface.co → Settings → Access Tokens (read).
    Set: export HF_API_KEY=hf_xxxx
    """

    def __init__(
        self,
        model:   str = config.HF_MODEL,
        api_key: str = "",
    ) -> None:
        self.model   = model
        self.api_key = api_key or os.getenv("HF_API_KEY", config.HF_API_KEY)
        if not self.api_key:
            raise ValueError("HuggingFace API key chưa set. export HF_API_KEY=hf_xxxx")
        self.api_url = f"https://api-inference.huggingface.co/models/{model}/v1/chat/completions"
        self._log(f"HuggingFace backend: {self.model}")

    def chat(self, messages: list[dict], **kwargs) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model":       self.model,
            "messages":    messages,
            "max_tokens":  kwargs.get("max_tokens", config.MAX_TOKENS),
            "temperature": kwargs.get("temperature", config.TEMPERATURE),
        }
        r = requests.post(self.api_url, headers=headers, json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


# ─────────────────────────────────────────────────────────────────────────────
# FACTORY
# ─────────────────────────────────────────────────────────────────────────────
def get_llm(backend: str = config.LLM_BACKEND) -> BaseLLM:
    """
    Tạo LLM instance theo backend.

    Usage:
        llm = get_llm("ollama")   # local free
        llm = get_llm("groq")     # cloud free tier
        llm = get_llm("huggingface")
    """
    backend = backend.lower()
    if backend == "ollama":
        return OllamaLLM()
    elif backend == "groq":
        return GroqLLM()
    elif backend in ("huggingface", "hf"):
        return HuggingFaceLLM()
    else:
        raise ValueError(f"Backend không hợp lệ: {backend!r}. Chọn: ollama | groq | huggingface")
