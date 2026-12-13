"""База знаний: разбор Markdown на разделы и поиск (BM25) без внешних зависимостей."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

_WORD = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_STOP = {
    "и", "в", "во", "на", "не", "что", "как", "а", "по", "с", "со", "к", "ко", "из", "за", "для",
    "или", "это", "у", "о", "об", "от", "до", "ли", "мне", "мой", "моя", "моё", "можно", "если",
    "то", "же", "бы", "но", "я", "мы", "вы", "есть", "будет", "ни", "уже", "ещё", "еще",
}
_PREFIX = 5  # грубая «нормализация» русских окончаний: обрезаем слово до первых символов


def tokenize(text: str) -> list[str]:
    tokens = []
    for w in _WORD.findall(text.lower().replace("ё", "е")):
        if w in _STOP:
            continue
        tokens.append(w[:_PREFIX])
    return tokens


@dataclass(frozen=True)
class Section:
    title: str
    body: str


@dataclass(frozen=True)
class Hit:
    section: Section
    score: float  # от 0 до 1: BM25, нормированный на «идеальное» совпадение


def parse_sections(markdown: str) -> list[Section]:
    sections: list[Section] = []
    title, lines = None, []
    for line in markdown.splitlines():
        if line.startswith("## "):
            if title is not None:
                sections.append(Section(title, "\n".join(lines).strip()))
            title, lines = line[3:].strip(), []
        elif title is not None:
            lines.append(line)
    if title is not None:
        sections.append(Section(title, "\n".join(lines).strip()))
    return sections


class KnowledgeBase:
    def __init__(self, sections: list[Section], k1: float = 1.5, b: float = 0.75):
        if not sections:
            raise ValueError("База знаний пуста")
        self.sections = sections
        self.k1, self.b = k1, b
        # заголовок весит больше тела: повторяем его в документе
        self._docs = [tokenize(f"{s.title} {s.title} {s.body}") for s in sections]
        self._avg = sum(len(d) for d in self._docs) / len(self._docs)
        n = len(self._docs)
        df: dict[str, int] = {}
        for d in self._docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    @classmethod
    def from_file(cls, path: str | Path) -> "KnowledgeBase":
        return cls(parse_sections(Path(path).read_text(encoding="utf-8")))

    def _bm25(self, query: list[str], doc: list[str]) -> float:
        score = 0.0
        for t in set(query):
            f = doc.count(t)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * len(doc) / self._avg)
            score += self._idf.get(t, 0.0) * f * (self.k1 + 1) / denom
        return score

    def search(self, question: str, top_k: int = 3) -> list[Hit]:
        q = tokenize(question)
        if not q:
            return []
        # максимум, достижимый для вопроса, если бы все его слова нашлись в документе.
        # Слова, которых нет в базе, считаются вдвое «дешевле» редких слов: они снижают оценку
        # (вопрос может быть не по теме), но не обнуляют её (город, время, «идёт» в обычном вопросе).
        unseen_idf = 0.5 * math.log(1 + (len(self._docs) + 0.5) / 0.5)
        ceiling = sum(self._idf.get(t, unseen_idf) for t in set(q)) * (self.k1 + 1) / (1 + self.k1)
        hits = [
            Hit(s, min(1.0, self._bm25(q, d) / ceiling))
            for s, d in zip(self.sections, self._docs)
        ]
        hits = [h for h in hits if h.score > 0]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
