"""Офлайн-оценка маршрутизации (поиск по базе + политика) без вызовов LLM.

Показывает, сколько вопросов бот отправит на ответ по базе, а сколько передаст оператору,
и находит ли поиск нужный раздел. Запуск: python scripts/run_evals.py [--min-accuracy 0.9]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportbot.kb import KnowledgeBase  # noqa: E402
from supportbot.policy import decide  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-accuracy", type=float, default=0.9)
    ap.add_argument("--min-retrieval", type=float, default=0.85)
    args = ap.parse_args()

    kb = KnowledgeBase.from_file(ROOT / "kb" / "faq.md")
    cases = json.loads((ROOT / "evals" / "routing_cases.json").read_text(encoding="utf-8"))

    route_ok = 0
    ret_total = ret_ok = 0
    bad_escalations = 0  # бот ответил там, где надо было передать оператору (опасная ошибка)
    for c in cases:
        hits = kb.search(c["q"])
        d = decide(c["q"], hits)
        ok = d.action == c["expect"]
        route_ok += ok
        if c["expect"] == "answer":
            ret_total += 1
            top = hits[0].section.title if hits else None
            ret_ok += top == c["section"]
            if top != c["section"]:
                print(f"RETRIEVAL MISS: {c['q']!r} нужен {c['section']!r}, нашли {top!r}")
        if not ok:
            if c["expect"] == "escalate":
                bad_escalations += 1
            top = hits[0] if hits else None
            print(f"FAIL: {c['q']!r} ожидали {c['expect']}, получили {d.action} ({d.reason}); "
                  f"top={top.section.title if top else None} score={top.score:.2f}" if top else
                  f"FAIL: {c['q']!r} ожидали {c['expect']}, получили {d.action} ({d.reason})")

    acc = route_ok / len(cases)
    retr = ret_ok / ret_total
    print(f"\nМаршрутизация: {route_ok}/{len(cases)} = {acc:.0%}")
    print(f"Поиск находит нужный раздел: {ret_ok}/{ret_total} = {retr:.0%}")
    print(f"Опасные ошибки (бот ответил вместо передачи оператору): {bad_escalations}")
    return 0 if acc >= args.min_accuracy and retr >= args.min_retrieval and bad_escalations == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
