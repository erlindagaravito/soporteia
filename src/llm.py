"""Cliente LLM opcional, compatible con la API de chat de OpenAI (Groq, OpenAI, OpenRouter, Ollama...)."""
from __future__ import annotations

import logging
import os
from typing import Any

import requests

from src import config

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


def _leer_secreto(nombre: str) -> str | None:
    """Lee primero de variables de entorno y luego de st.secrets (Streamlit Cloud)."""
    valor = os.getenv(nombre)
    if valor:
        return valor
    try:
        import streamlit as st

        return st.secrets.get(nombre)  # type: ignore[no-any-return]
    except Exception:
        return None


class LLMClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: int = config.LLM_TIMEOUT_S):
        self.api_key = api_key if api_key is not None else _leer_secreto("LLM_API_KEY")
        self.base_url = (base_url or _leer_secreto("LLM_BASE_URL") or config.DEFAULT_LLM_BASE_URL).rstrip("/")
        self.model = model or _leer_secreto("LLM_MODEL") or config.DEFAULT_LLM_MODEL
        self.timeout = timeout

    @property
    def disponible(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict] | None = None,
             temperature: float = 0.2, max_tokens: int = 700) -> dict[str, Any]:
        """Devuelve el mensaje del asistente (dict con 'content' y opcionalmente 'tool_calls')."""
        if not self.disponible:
            raise LLMError("No hay API key configurada.")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise LLMError(f"Error de conexión con el LLM: {exc}") from exc
        if resp.status_code != 200:
            raise LLMError(f"El LLM respondió {resp.status_code}: {resp.text[:300]}")
        try:
            return resp.json()["choices"][0]["message"]
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMError("Respuesta del LLM con formato inesperado.") from exc

    def completar(self, system: str, user: str, **kwargs: Any) -> str:
        msg = self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], **kwargs)
        return (msg.get("content") or "").strip()
