"""Обёртка над Gemini API. Остальной код зависит только от протокола LLM."""
from __future__ import annotations

import os
from typing import Protocol


class LLM(Protocol):
    async def generate(self, system: str, prompt: str) -> str: ...


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        from google import genai  # импорт здесь: тесты и evals не требуют SDK и ключа

        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Не задан GEMINI_API_KEY (см. .env.example)")
        self._client = genai.Client(api_key=key)
        self._model = model or os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

    async def generate(self, system: str, prompt: str) -> str:
        from google.genai import types

        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system, temperature=0.2, max_output_tokens=500
            ),
        )
        return (response.text or "").strip()
