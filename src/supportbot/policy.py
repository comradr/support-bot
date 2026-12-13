"""Политика маршрутизации: ответить по базе знаний или передать оператору."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .kb import Hit

MIN_SCORE = 0.30  # ниже — в базе нет релевантного ответа

# Темы, которые бот не обсуждает сам: деньги в споре, юридические угрозы, персональные данные.
_SENSITIVE = re.compile(
    r"юрист|адвокат|суд[ауе]?\b|иск\b|претензи|роспотребнадзор|прокуратур|мошенни|обман|"
    r"компенсац|неустойк|штраф|верните\s+деньги|оператор|живой\s+человек|менеджер|"
    r"персональн|паспорт|cvv|cvc|код\s+из\s+(?:смс|sms)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Decision:
    action: str  # "answer" | "escalate"
    reason: str


def decide(question: str, hits: list[Hit]) -> Decision:
    if _SENSITIVE.search(question):
        return Decision("escalate", "sensitive_topic")
    if not hits or hits[0].score < MIN_SCORE:
        return Decision("escalate", "no_kb_match")
    return Decision("answer", "kb_match")
