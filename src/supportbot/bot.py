"""Telegram-бот (aiogram 3). Запуск: python -m supportbot.bot"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message
from dotenv import load_dotenv

from .kb import KnowledgeBase
from .llm import GeminiLLM
from .service import SupportService

log = logging.getLogger("supportbot")

WELCOME = (
    "Здравствуйте! Я бот поддержки Demo Shop. Могу ответить про доставку, оплату, возврат и заказы. "
    "Если не смогу помочь, передам вопрос оператору."
)


def build_dispatcher(service: SupportService, operator_chat_id: int | None) -> Dispatcher:
    dp = Dispatcher()

    @dp.message(CommandStart())
    async def start(message: Message) -> None:
        await message.answer(WELCOME)

    @dp.message(F.text)
    async def on_text(message: Message, bot: Bot) -> None:
        reply = await service.handle(message.text)
        await message.answer(reply.text)
        # В лог пишем только маршрут и причину, текст вопроса (может содержать ПДн) не логируем.
        log.info("chat=%s action=%s reason=%s", message.chat.id, reply.action, reply.reason)
        if reply.action == "escalate" and operator_chat_id:
            user = message.from_user
            who = f"@{user.username}" if user and user.username else f"id {message.chat.id}"
            await bot.send_message(
                operator_chat_id,
                f"Нужен оператор ({reply.reason}) — {who}:\n{message.text[:1000]}",
            )

    return dp


async def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("Не задан TELEGRAM_BOT_TOKEN (см. .env.example)")
    kb_path = Path(os.environ.get("KB_PATH", "kb/faq.md"))
    operator = os.environ.get("OPERATOR_CHAT_ID")
    service = SupportService(KnowledgeBase.from_file(kb_path), GeminiLLM())
    dp = build_dispatcher(service, int(operator) if operator else None)
    await dp.start_polling(Bot(token))


if __name__ == "__main__":
    asyncio.run(main())
