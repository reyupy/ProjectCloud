"""Read-only Telegram interface to the monitor SQLite database (aiogram 3)."""
from __future__ import annotations

import asyncio
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from contextlib import closing

from .cli import load_env

load_env(os.getenv("MONITOR_ENV_FILE", ".env"))

from aiogram import Bot, Dispatcher
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

DB_PATH = os.getenv("MONITOR_STATE_DB", ".local/state.sqlite3")
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
# Optional HTTP/HTTPS proxy, e.g. http://127.0.0.1:8080
TELEGRAM_PROXY = os.getenv("TELEGRAM_PROXY", "").strip()
ALLOWED_IDS = {int(x.strip()) for x in os.getenv("TELEGRAM_ALLOWED_USER_IDS", "").split(",") if x.strip()}


def _db():
    path = Path(DB_PATH).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"База данных не найдена: {path}. Сначала запусти мониторинг.")
    # Bot is strictly read-only; it cannot change monitoring state.
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def _period(text: str) -> tuple[datetime, str]:
    now = datetime.now(timezone.utc)
    low = text.lower()
    if "недел" in low or "7 д" in low:
        return now - timedelta(days=7), "7 дней"
    if "месяц" in low or "30 д" in low:
        return now - timedelta(days=30), "30 дней"
    if "час" in low:
        match = re.search(r"(\d+)\s*час", low)
        hours = int(match.group(1)) if match else 24
        return now - timedelta(hours=min(hours, 24 * 30)), f"{hours} ч."
    match = re.search(r"(\d+)\s*д", low)
    days = int(match.group(1)) if match else 1
    return now - timedelta(days=min(days, 365)), f"{days} дней" if days != 1 else "24 часа"


def _summary(text: str) -> str:
    since, period = _period(text)
    since_s = since.isoformat()
    with closing(_db()) as db:
        system = db.execute("SELECT name,environment FROM systems WHERE system_id='default'").fetchone()
        latest = db.execute("SELECT * FROM monitoring_runs ORDER BY started_at DESC LIMIT 1").fetchone()
        run_stats = db.execute("""SELECT COUNT(*) runs, COALESCE(SUM(new_errors),0) errors,
            COALESCE(SUM(group_count),0) groups, COALESCE(SUM(warning_count),0) warnings
            FROM monitoring_runs WHERE started_at>=?""", (since_s,)).fetchone()
        open_incidents = db.execute("SELECT COUNT(*) FROM incidents WHERE status='open'").fetchone()[0]
        total_incidents = db.execute("SELECT COUNT(*) FROM incidents WHERE last_seen>=?", (since_s,)).fetchone()[0]
        services = db.execute("SELECT COUNT(*) FROM services").fetchone()[0]
        top = db.execute("""SELECT service_name,COUNT(*) n FROM error_events
            WHERE occurred_at>=? GROUP BY service_name ORDER BY n DESC LIMIT 5""", (since_s,)).fetchall()
        sources = db.execute("SELECT COUNT(*) FROM data_sources").fetchone()[0]
        error_total = db.execute("SELECT COUNT(*) FROM error_events WHERE occurred_at>=?", (since_s,)).fetchone()[0]
    lines = [f"📊 Сводка {system['name'] if system else 'системы мониторинга'}",
             f"Период: {period}", "",
             f"🧩 Сервисов: {services}", f"🔌 Источников данных: {sources}",
             f"🔎 Запусков мониторинга: {run_stats['runs']}",
             f"❗ Сохранённых уникальных ошибок: {error_total}",
             f"🧱 Групп ошибок в запусках: {run_stats['groups']}",
             f"🚨 Открытых инцидентов: {open_incidents}",
             f"Инцидентов, затронутых за период: {total_incidents}",
             f"⚠️ Предупреждений в отчётах: {run_stats['warnings']}"]
    if latest:
        lines += ["", "Последняя проверка:",
                  f"• Время: {latest['started_at']}",
                  f"• Статус: {latest['status']}",
                  f"• Свежесть источника: {latest['freshness']}",
                  f"• Ошибок в последнем запуске: {latest['new_errors']}"]
    if top:
        lines += ["", "Топ сервисов по числу сохранённых ошибок:"]
        lines += [f"• {r['service_name']}: {r['n']}" for r in top]
    return "\n".join(lines)


def _errors(text: str) -> str:
    since, period = _period(text)
    with closing(_db()) as db:
        total = db.execute("SELECT COUNT(*) FROM error_events WHERE occurred_at>=?", (since.isoformat(),)).fetchone()[0]
        rows = db.execute("""SELECT service_name,COUNT(*) n FROM error_events
            WHERE occurred_at>=? GROUP BY service_name ORDER BY n DESC LIMIT 10""", (since.isoformat(),)).fetchall()
        recent = db.execute("""SELECT occurred_at,service_name,message FROM error_events
            WHERE occurred_at>=? ORDER BY occurred_at DESC LIMIT 5""", (since.isoformat(),)).fetchall()
    lines = [f"❗ Ошибки за {period}: {total}"]
    if rows:
        lines += ["", "По сервисам:"] + [f"• {r['service_name']}: {r['n']}" for r in rows]
    if recent:
        lines += ["", "Последние ошибки:"]
        lines += [f"• {r['occurred_at']} | {r['service_name']}\n  {r['message'][:220]}" for r in recent]
    return "\n".join(lines)


def _incidents(_: str = "") -> str:
    with closing(_db()) as db:
        rows = db.execute("""SELECT service_name,title,status,occurrences,first_seen,last_seen
            FROM incidents WHERE status='open' ORDER BY last_seen DESC LIMIT 20""").fetchall()
    if not rows:
        return "✅ Открытых инцидентов нет."
    lines = [f"🚨 Открытые инциденты: {len(rows)}"]
    for r in rows:
        lines += ["", f"• {r['service_name']} — {r['title'][:180]}",
                  f"  Повторений: {r['occurrences']}; последнее: {r['last_seen']}"]
    return "\n".join(lines)


def _status(_: str = "") -> str:
    with closing(_db()) as db:
        latest = db.execute("SELECT * FROM monitoring_runs ORDER BY started_at DESC LIMIT 1").fetchone()
        sources = db.execute("SELECT * FROM data_sources").fetchall()
        checkpoint = db.execute("SELECT source,timestamp FROM checkpoints").fetchall()
    if not latest:
        return "Пока нет сохранённых запусков мониторинга."
    lines = ["🖥 Статус мониторинга", f"Последний запуск: {latest['started_at']}",
             f"Результат: {latest['status']}", f"Свежесть логов: {latest['freshness']}",
             f"Покрытие окна: {latest['window_coverage']}",
             f"Ошибок: {latest['new_errors']}; групп: {latest['group_count']}"]
    if sources:
        lines += ["", "Источники:"]
        lines += [f"• {s['kind']} {s['index_pattern'] or ''}: {s['last_status']} ({s['last_checked_at']})" for s in sources]
    if checkpoint:
        lines += ["", "Контрольные точки:"] + [f"• {c['timestamp']}" for c in checkpoint]
    return "\n".join(lines)


def _services(_: str = "") -> str:
    with closing(_db()) as db:
        rows = db.execute("SELECT service_name,total_errors,first_seen,last_seen FROM services ORDER BY total_errors DESC").fetchall()
    if not rows:
        return "Сервисы пока не обнаружены."
    lines = [f"🧩 Сервисы ({len(rows)}):"]
    lines += [f"• {r['service_name']}: {r['total_errors']} ошибок; последнее событие {r['last_seen']}" for r in rows[:30]]
    return "\n".join(lines)


HELP = """Я читаю сводки из SQLite базы мониторинга.

Примеры запросов:
• Общая сводка
• Ошибки за сутки
• Ошибки за 7 дней
• Ошибки за 12 часов
• Открытые инциденты
• Статус мониторинга
• Сервисы

Команды: /summary, /errors, /incidents, /status, /services, /help"""


def _allowed(message: Message) -> bool:
    return bool(message.from_user and (not ALLOWED_IDS or message.from_user.id in ALLOWED_IDS))


async def _reply(message: Message, builder, text: str = ""):
    if not _allowed(message):
        await message.answer("Доступ запрещён. Обратитесь к администратору мониторинга.")
        return
    try:
        result = builder(text)
    except (sqlite3.Error, OSError, ValueError) as exc:
        result = f"Не удалось прочитать базу: {type(exc).__name__}: {exc}"
    # Telegram message limit is 4096 characters.
    for start in range(0, len(result), 3900):
        await message.answer(result[start:start + 3900])


async def main():
    if not TOKEN:
        raise RuntimeError("Укажи TELEGRAM_BOT_TOKEN в .env")
    if not ALLOWED_IDS:
        raise RuntimeError("Укажи TELEGRAM_ALLOWED_USER_IDS в .env — ID пользователей, которым разрешён доступ")
    # aiohttp does not automatically use every Windows system proxy setting.
    # Pass an explicit proxy when TELEGRAM_PROXY is configured.
    session = AiohttpSession(proxy=TELEGRAM_PROXY) if TELEGRAM_PROXY else None
    bot = Bot(token=TOKEN, session=session) if session else Bot(token=TOKEN)
    dp = Dispatcher()
    @dp.message(CommandStart())
    async def start(message: Message):
        await _reply(message, lambda _: HELP)
    @dp.message(Command("help"))
    async def help_cmd(message: Message):
        await _reply(message, lambda _: HELP)
    @dp.message(Command("summary"))
    async def summary_cmd(message: Message):
        await _reply(message, _summary, message.text or "")
    @dp.message(Command("errors"))
    async def errors_cmd(message: Message):
        await _reply(message, _errors, message.text or "")
    @dp.message(Command("incidents"))
    async def incidents_cmd(message: Message):
        await _reply(message, _incidents)
    @dp.message(Command("status"))
    async def status_cmd(message: Message):
        await _reply(message, _status)
    @dp.message(Command("services"))
    async def services_cmd(message: Message):
        await _reply(message, _services)
    @dp.message()
    async def natural_query(message: Message):
        text = message.text or ""
        low = text.lower()
        if any(word in low for word in ("инцидент", "проблем")):
            await _reply(message, _incidents, text)
        elif any(word in low for word in ("ошиб", "error")):
            await _reply(message, _errors, text)
        elif any(word in low for word in ("статус", "последн", "провер")):
            await _reply(message, _status, text)
        elif "сервис" in low:
            await _reply(message, _services, text)
        elif any(word in low for word in ("сводк", "систем", "итог", "недел", "сутк")):
            await _reply(message, _summary, text)
        else:
            await message.answer("Не понял запрос. Напиши /help — там примеры.")
    try:
        await dp.start_polling(bot)
    finally:
        await bot.session.close()


def run_cli():
    asyncio.run(main())


if __name__ == "__main__":
    run_cli()
