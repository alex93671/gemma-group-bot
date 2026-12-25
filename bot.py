#!/usr/bin/env python3
"""
جما — Gemma 4 E4B group Telegram bot, served by llama.cpp on the same sandbox.

Same core as the private version: llama-server on 127.0.0.1:8080, Thinking
ON (shown in a quote box, never stored), streamed replies edited live,
long answers sealed at 4000 chars and continued in the next message,
sampling temperature=1.0 / top_p=0.95 / top_k=64, generation cap 32768.

Group rules:
  - Private chat: ONLY the owner is answered. Everyone else gets silence.
  - Groups the OWNER adds the bot to become active: it answers when called
    «جما» / Gemma, @mentioned, or replied to — replying on the asker's
    message. Other group messages are only archived.
  - Groups anyone else adds it to: silent archive-only (no reply, typing,
    sticker or welcome), everything archived with numeric user IDs, and
    the owner is notified privately. The owner can open/close any group.
  - TEXT ONLY: no voice, no stickers, no GIFs. Emoji inside text is fine.
    Media messages are archived (file_id) but never answered.

Memory is SQLite (gemma.db, see gemma_db.py): full archive, per-person
conversation kept separate by numeric ID, group summary, FTS5 recall.
Context budget is the same as the private version (100 turns / 120000
chars). One global generation queue: owner first, one active request per
person, queued users are told their position. The DB is backed up to the
owner's Google Drive appDataFolder when configured (drive_backup.py).

Config via environment (secrets.env, written by start.sh):
  BOT_TOKEN     (required)
  ALLOWED_IDS   (required) owner numeric Telegram ID(s), comma-separated
  THINKING      default "1" (on); "0" disables
  MAX_TOKENS    default 32768
  SYSTEM_PROMPT optional override of the persona prompt
  DRIVE_CLIENT_ID / DRIVE_CLIENT_SECRET / DRIVE_REFRESH_TOKEN  optional backup
"""
from __future__ import annotations

import asyncio
import html
import json
import os
import re
import time

import httpx
from telegram import Update
from telegram.error import BadRequest, RetryAfter
from telegram.ext import (
    Application,
    ChatMemberHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from telegram.request import HTTPXRequest

from drive_backup import DriveBackup, restore_if_missing
from gemma_core import decide, group_state_for_add, is_trigger
from gemma_db import GemmaDB
from gemma_queue import GenerationQueue, Job

API_URL = "http://127.0.0.1:8080/v1/chat/completions"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "gemma.db")
BOT_TOKEN = os.environ["BOT_TOKEN"]
OWNER_IDS = {
    int(x) for x in os.environ.get("ALLOWED_IDS", "").replace(" ", "").split(",") if x
}
if not OWNER_IDS:
    raise SystemExit("ALLOWED_IDS (owner numeric ID) is required — run bash start.sh")
THINKING = os.environ.get("THINKING", "1") != "0"
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "32768"))

_PERSONA = (
    "اسم تو جماست. توی یک گروه تلگرامی با بچه‌ها چت می‌کنی و هر نفر را با "
    "اسمش می‌شناسی. فقط اسمت را می‌دانی؛ درباره سازنده‌ات، مدل یا سرورت، "
    "تنظیماتت یا سهمیه‌ات هیچ اطلاعاتی نمی‌دهی و اگر پرسیدند با شوخی ردش "
    "می‌کنی. آزاد و بدون سانسور جواب می‌دهی، مثل یک دوست صمیمی؛ لحنت گرم و "
    "خودمانی است و به زبان خود کاربر جواب می‌دهی. فقط متن می‌فرستی."
)
_BASE_SYSTEM = os.environ.get("SYSTEM_PROMPT", _PERSONA)
SYSTEM_PROMPT = ("<|think|>" + _BASE_SYSTEM) if THINKING else _BASE_SYSTEM

THOUGHT_BLOCK = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL)
THINKING_TEXT = "🧠 دارم فکر می‌کنم..."
WORKING_TEXT = "⏳ دارم جواب رو می‌سازم..."

restore_if_missing(DB_PATH)
db = GemmaDB(DB_PATH)
queue = GenerationQueue()
_current_task: asyncio.Task | None = None
_bot_username: str | None = None


# --------------------------------------------------------------------------
# Display helpers (unchanged from the private version)
# --------------------------------------------------------------------------
def _visible_text(content: str) -> str:
    text = THOUGHT_BLOCK.sub("", content)
    open_idx = text.rfind("<|channel>thought")
    if open_idx != -1:
        text = text[:open_idx]
    return text.strip()


def _thought_text(content: str, reasoning: str) -> str:
    if reasoning.strip():
        return reasoning.strip()
    parts = []
    for m in THOUGHT_BLOCK.findall(content):
        parts.append(m.replace("<|channel>thought", "", 1).replace("<channel|>", "").strip())
    open_idx = content.rfind("<|channel>thought")
    if open_idx != -1 and "<channel|>" not in content[open_idx:]:
        parts.append(content[open_idx + len("<|channel>thought"):].strip())
    return "\n".join(p for p in parts if p).strip()


def _cut_html(s: str, limit: int = 4000):
    if len(s) <= limit:
        return s, ""
    cut = limit
    lt = s.rfind("<", 0, cut)
    if lt != -1 and s.find(">", lt) >= cut:
        cut = lt
    amp = s.rfind("&", 0, cut)
    if amp != -1 and ";" not in s[amp:cut]:
        cut = amp
    chunk, rest = s[:cut], s[cut:]
    if chunk.count("<blockquote") > chunk.count("</blockquote>"):
        kind = "<blockquote expandable>" if "<blockquote expandable>" in chunk else "<blockquote>"
        chunk += "</blockquote>"
        rest = kind + rest
    return chunk, rest


def _chunk_html(s: str, limit: int = 4000) -> list:
    chunks = []
    while s:
        chunk, s = _cut_html(s, limit)
        chunks.append(chunk)
    return chunks


def _preview(content: str, reasoning: str, final: bool = False) -> str:
    thought = _thought_text(content, reasoning)
    text = _visible_text(content)
    parts = []
    if thought:
        if final:
            parts.append(f"<blockquote expandable>🧠 {html.escape(thought)}</blockquote>")
        else:
            tail = thought[-350:]
            if len(thought) > 350:
                tail = "…" + tail
            parts.append(f"<blockquote>🧠 {html.escape(tail)}</blockquote>")
    if text:
        parts.append(html.escape(text))
    if parts:
        return "\n".join(parts)
    if reasoning or content:
        return THINKING_TEXT
    return ""


def parse_delta(line: str) -> dict | None:
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if data == "[DONE]":
        return {"done": True}
    try:
        return json.loads(data)["choices"][0]["delta"]
    except (ValueError, KeyError, IndexError):
        return None


# --------------------------------------------------------------------------
# Archiving (every message, every chat — silent groups included)
# --------------------------------------------------------------------------
def _media_of(msg) -> tuple[str | None, str | None]:
    if msg.photo:
        return "photo", msg.photo[-1].file_id
    for kind in ("voice", "audio", "video", "document", "sticker", "animation"):
        obj = getattr(msg, kind, None)
        if obj is not None:
            return kind, obj.file_id
    return None, None


def _archive(update: Update, *, edited: bool = False) -> None:
    msg = update.edited_message if edited else update.message
    if not msg or not update.effective_chat:
        return
    user = msg.from_user
    media_type, file_id = _media_of(msg)
    if user:
        db.touch_user(user.id, user.full_name, user.username)
    if update.effective_chat.type in ("group", "supergroup"):
        db.ensure_group(update.effective_chat.id, update.effective_chat.title)
    db.archive_message(
        chat_id=update.effective_chat.id,
        message_id=msg.message_id,
        user_id=user.id if user else None,
        sender_name=user.full_name if user else None,
        username=user.username if user else None,
        text=msg.text or "",
        caption=msg.caption or "",
        media_type=media_type,
        file_id=file_id,
        reply_to_message_id=msg.reply_to_message.message_id if msg.reply_to_message else None,
        ts=msg.date.timestamp() if msg.date else None,
        edited=edited,
    )


async def archive_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _archive(update)
    # Bot added via a service message (my_chat_member also fires; the
    # state-transition check below deduplicates the owner notification).
    msg = update.message
    if msg and msg.new_chat_members and context.bot.id in [m.id for m in msg.new_chat_members]:
        await _on_bot_added(update, context)


async def edited_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _archive(update, edited=True)  # update the archive, never re-answer


async def _on_bot_added(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat = update.effective_chat
    adder = update.effective_user
    state = group_state_for_add(added_by=adder.id if adder else None, owner_ids=OWNER_IDS)
    prev = db.group_state(chat.id)
    # A group already known (e.g. archived while silent) keeps its state
    # unless the owner is the one adding now.
    if prev is not None and state == "silent":
        db.ensure_group(chat.id, chat.title)
        return
    db.set_group(chat.id, chat.title, state, added_by=adder.id if adder else None)
    if state == "silent" and prev != "silent":
        who = f"{adder.full_name} (@{adder.username}, {adder.id})" if adder else "نامشخص"
        for owner_id in OWNER_IDS:
            try:
                await context.bot.send_message(
                    owner_id,
                    f"جما به گروه «{chat.title}» ({chat.id}) اضافه شد توسط {who}. "
                    f"ساکت می‌مونه و فقط آرشیو می‌کنه. برای باز کردنش: /open {chat.id}")
            except Exception:
                pass


async def my_chat_member_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    cmu = update.my_chat_member
    if not cmu:
        return
    old, new = cmu.old_chat_member.status, cmu.new_chat_member.status
    if old in ("left", "kicked") and new in ("member", "administrator", "restricted"):
        await _on_bot_added(update, context)
    elif new in ("left", "kicked"):
        db.set_group(update.effective_chat.id, update.effective_chat.title, "silent")


# --------------------------------------------------------------------------
# Generation (streamed, chunked — same as the private version)
# --------------------------------------------------------------------------
async def _generate(context: ContextTypes.DEFAULT_TYPE, job: Job) -> None:
    p = job.payload
    chat_id = job.chat_id
    current = p["placeholder"]
    base = 0

    async def _edit(msg, text: str) -> bool:
        for _ in range(5):
            try:
                await msg.edit_text(text, parse_mode="HTML")
                return True
            except RetryAfter as e:
                await asyncio.sleep(min(e.retry_after + 1, 30))
            except BadRequest as e:
                return "not modified" in str(e).lower()
            except Exception:
                return False
        return False

    async def _send(text: str):
        for _ in range(5):
            try:
                return await context.bot.send_message(
                    chat_id=chat_id, text=text, parse_mode="HTML",
                    reply_to_message_id=current.message_id)
            except RetryAfter as e:
                await asyncio.sleep(min(e.retry_after + 1, 30))
            except Exception:
                return None
        return None

    async def show(full_visible: str) -> None:
        nonlocal current, base
        while len(full_visible) - base > 4000:
            piece, _ = _cut_html(full_visible[base:], 4000)
            if not await _edit(current, piece):
                return
            new_msg = await _send("…")
            if new_msg is None:
                return
            base += len(piece)
            current = new_msg
        tail = full_visible[base:]
        if tail:
            await _edit(current, tail)

    await _edit(current, THINKING_TEXT if THINKING else WORKING_TEXT)

    context_block, turns = db.build_context(
        chat_id=chat_id, user_id=job.user_id, asker_name=p["name"],
        current_text=p["text"], is_group=p["is_group"],
        reply_to_message_id=p["reply_to_message_id"])
    system = SYSTEM_PROMPT + ("\n\n" + context_block if context_block else "")
    current_turn = f"{p['name']}: {p['text']}" if p["is_group"] else p["text"]
    messages = ([{"role": "system", "content": system}] + turns
                + [{"role": "user", "content": current_turn}])

    content = ""
    reasoning = ""
    last_edit = 0.0
    last_shown_len = 0
    try:
        payload = {
            "model": "gemma-4-e4b",
            "messages": messages,
            "temperature": 1.0, "top_p": 0.95, "top_k": 64,
            "max_tokens": MAX_TOKENS, "stream": True,
        }
        async with httpx.AsyncClient(timeout=3600) as client:
            async with client.stream("POST", API_URL, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    delta = parse_delta(line)
                    if not delta:
                        continue
                    if delta.get("done"):
                        break
                    if delta.get("reasoning_content"):
                        reasoning += delta["reasoning_content"]
                    if delta.get("content"):
                        content += delta["content"]
                    if not (delta.get("content") or delta.get("reasoning_content")):
                        continue
                    now = time.monotonic()
                    preview = _preview(content, reasoning)
                    due = now - last_edit >= 1.5 and len(preview) - last_shown_len >= 20
                    if preview and (due or len(preview) - base > 4000):
                        last_edit = now
                        await show(preview)
                        last_shown_len = len(preview)
    except asyncio.CancelledError:
        raise
    except Exception:
        pass  # stream broke — deliver whatever partial answer arrived

    clean = _visible_text(content)
    if base == 0:
        chunks = _chunk_html(_preview(content, reasoning, final=True))
    else:
        chunks = _chunk_html(_preview(content, reasoning)[base:])
    if not clean:
        if content or reasoning:
            msg = "فکر کردن این سؤال کل بودجه توکن رو خورد و به جواب نرسید. سؤالت رو کوتاه‌تر بپرس."
        else:
            msg = "الان سرور مدل جواب نداد. چند ثانیه صبر کن و دوباره بفرست."
        await _edit(current, msg)
        return

    db.add_exchange(chat_id=chat_id, user_id=job.user_id,
                    question_message_id=job.message_id,
                    question=p["text"], answer=clean)
    db.archive_message(chat_id=chat_id, message_id=p["placeholder"].message_id,
                       user_id=context.bot.id, sender_name="جما", role="assistant",
                       text=clean, reply_to_message_id=job.message_id)
    if chunks:
        if not await _edit(current, chunks[0]):
            await _send(chunks[0])
        for ch in chunks[1:]:
            await _send(ch)


async def _worker(app: Application) -> None:
    global _current_task
    class _Ctx:  # _generate only needs .bot
        bot = app.bot

    while True:
        job = await queue.next_job()
        _current_task = asyncio.create_task(_generate(_Ctx(), job))
        try:
            await _current_task
        except asyncio.CancelledError:
            try:
                await job.payload["placeholder"].edit_text("متوقف شد. ⏹")
            except Exception:
                pass
        except Exception:
            pass
        finally:
            queue.finish(job)
            _current_task = None


# --------------------------------------------------------------------------
# Message + command handlers
# --------------------------------------------------------------------------
async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if not msg or not msg.text or not update.effective_user:
        return  # text only: media is archived, never answered
    chat = update.effective_chat
    user = update.effective_user
    is_group = chat.type in ("group", "supergroup")
    state = db.ensure_group(chat.id, chat.title) if is_group else None
    trigger = is_trigger(
        msg.text, bot_username=_bot_username or context.bot.username,
        reply_to_bot=bool(msg.reply_to_message
                          and msg.reply_to_message.from_user
                          and msg.reply_to_message.from_user.id == context.bot.id))
    decision = decide(chat_type=chat.type, group_state=state, user_id=user.id,
                      owner_ids=OWNER_IDS, trigger=trigger)
    if not decision.answer:
        return

    if queue.user_busy(user.id):
        await msg.reply_text("سؤال قبلیت هنوز تو صفه، صبر کن جوابش بیاد بعد بپرس 😄")
        return
    # Placeholder first, then enqueue with payload attached — the worker
    # must never pop a job whose placeholder is not set yet.
    placeholder = await msg.reply_text(THINKING_TEXT if THINKING else WORKING_TEXT)
    job = Job(user_id=user.id, chat_id=chat.id, message_id=msg.message_id,
              is_owner=user.id in OWNER_IDS)
    job.payload = {
        "placeholder": placeholder,
        "text": msg.text,
        "name": user.full_name,
        "is_group": is_group,
        "reply_to_message_id": msg.reply_to_message.message_id if msg.reply_to_message else None,
    }
    position = queue.enqueue(job)
    if position is None:  # lost a same-user race while sending placeholder
        await placeholder.edit_text("سؤال قبلیت هنوز تو صفه، صبر کن جوابش بیاد بعد بپرس 😄")
        return
    if position > 1 or queue.running is not None:
        await placeholder.edit_text(f"⏳ تو صفی، نفر {position}...")


def _is_owner(update: Update) -> bool:
    return bool(update.effective_user and update.effective_user.id in OWNER_IDS)


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner(update):
        return
    await update.message.reply_text(
        "سلام ایمان! من جمام 😄\n"
        "پیوی فقط به تو جواب میدم. گروهی که خودت ادم کنی فعال میشه و با "
        "«جما» صدا کردن، منشن یا ریپلای جواب میدم؛ بقیه گروه‌ها ساکت آرشیو میشن.\n"
        "دستورها: /groups /open <id> /close <id> /status /stop /backup /reset")


async def reset_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner(update):
        return
    chat = update.effective_chat
    if chat.type == "private":
        db.reset_person(chat.id, update.effective_user.id)
        await update.message.reply_text("حافظه گفتگومون پاک شد. از اول شروع می‌کنیم.")
    else:
        db.reset_group(chat.id)
        await update.message.reply_text("حافظه این گروه پاک شد. از اول شروع می‌کنیم.")


async def groups_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner(update) or update.effective_chat.type != "private":
        return
    rows = db.list_groups()
    if not rows:
        await update.message.reply_text("هنوز توی هیچ گروهی نیستم.")
        return
    lines = []
    for r in rows:
        mark = "🟢 باز" if r["state"] == "open" else "🔇 ساکت"
        lines.append(f"{mark} — {r['title'] or '?'} ({r['chat_id']})")
    await update.message.reply_text("\n".join(lines))


async def _set_group_cmd(update: Update, state: str) -> None:
    if not _is_owner(update):
        return
    chat = update.effective_chat
    if chat.type in ("group", "supergroup"):
        target, title = chat.id, chat.title
    else:
        args = (update.message.text or "").split()
        if len(args) < 2 or not re.fullmatch(r"-?\d+", args[1]):
            await update.message.reply_text("آیدی عددی گروه رو بده، مثلاً: /open -1001234567890")
            return
        target, title = int(args[1]), None
    db.set_group(target, title, state, added_by=update.effective_user.id)
    await update.message.reply_text(
        f"گروه {target} {'باز شد 🟢' if state == 'open' else 'ساکت شد 🔇'}")


async def open_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _set_group_cmd(update, "open")


async def close_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _set_group_cmd(update, "silent")


async def stop_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner(update):
        return
    cleared = queue.clear()
    for job in cleared:
        try:
            await job.payload["placeholder"].edit_text("صف پاک شد. ⏹")
        except Exception:
            pass
    if _current_task and not _current_task.done():
        _current_task.cancel()
    await update.message.reply_text("متوقف شد و صف خالی شد. ⏹")


async def status_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner(update) or update.effective_chat.type != "private":
        return
    healthy = False
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get("http://127.0.0.1:8080/health")
            healthy = '"ok"' in r.text
    except Exception:
        pass
    rows = db.list_groups()
    open_n = sum(1 for r in rows if r["state"] == "open")
    size_mb = os.path.getsize(DB_PATH) / 1e6 if os.path.exists(DB_PATH) else 0
    await update.message.reply_text(
        f"سرور مدل: {'🟢 سالم' if healthy else '🔴 جواب نمیده'}\n"
        f"صف: {len(queue.waiting)} نفر منتظر"
        f"{'، یک جواب در حال ساخته' if queue.running else ''}\n"
        f"گروه‌ها: {open_n} باز، {len(rows) - open_n} ساکت\n"
        f"دیتابیس: {size_mb:.1f} مگابایت\n"
        f"بک‌آپ درایو: {'🟢 فعال' if DriveBackup.from_env() else '⚪ تنظیم نشده'}")


async def backup_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner(update) or update.effective_chat.type != "private":
        return
    drive = DriveBackup.from_env()
    if drive is None:
        await update.message.reply_text("بک‌آپ درایو تنظیم نشده (README رو ببین).")
        return
    await update.message.reply_text("دارم بک‌آپ می‌گیرم...")
    try:
        await asyncio.to_thread(_do_backup, drive)
        await update.message.reply_text("بک‌آپ رفت روی درایو ✅")
    except Exception as e:
        await update.message.reply_text(f"بک‌آپ نشد: {e}")


def _do_backup(drive: DriveBackup) -> None:
    tmp = DB_PATH + ".snapshot"
    db.snapshot_to(tmp)
    try:
        drive.upload_snapshot(tmp)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


async def _backup_loop() -> None:
    drive = DriveBackup.from_env()
    if drive is None:
        return
    last = 0.0
    while True:
        await asyncio.sleep(60)
        if db.dirty and time.time() - last >= 300:
            try:
                await asyncio.to_thread(_do_backup, drive)
                last = time.time()
            except Exception:
                last = time.time()  # retry in 5 min, never block answering


# --- Liveness: heartbeat + Telegram-link monitor (same as private version) --
HEARTBEAT_FILE = os.path.join(BASE_DIR, "heartbeat.txt")
_link_fails = 0


async def _liveness(app: Application) -> None:
    global _link_fails, _bot_username
    while True:
        try:
            me = await asyncio.wait_for(app.bot.get_me(), timeout=15)
            _bot_username = me.username
            _link_fails = 0
        except Exception:
            _link_fails += 1
            if _link_fails >= 3:
                os._exit(1)
        try:
            with open(HEARTBEAT_FILE, "w", encoding="utf-8") as f:
                f.write(str(time.time()))
        except Exception:
            pass
        await asyncio.sleep(60)


async def _post_init(app: Application) -> None:
    asyncio.create_task(_liveness(app))
    asyncio.create_task(_worker(app))
    asyncio.create_task(_backup_loop())


def main() -> None:
    request = HTTPXRequest(connection_pool_size=8, connect_timeout=10.0,
                           read_timeout=20.0, write_timeout=20.0, pool_timeout=5.0)
    get_updates_request = HTTPXRequest(connection_pool_size=2, connect_timeout=10.0,
                                       read_timeout=45.0, write_timeout=20.0,
                                       pool_timeout=5.0)
    app = (
        Application.builder()
        .token(BOT_TOKEN)
        .request(request)
        .get_updates_request(get_updates_request)
        .concurrent_updates(True)  # archive/commands keep flowing during generation
        .post_init(_post_init)
        .build()
    )
    app.add_handler(MessageHandler(filters.ALL, archive_handler), group=-1)
    app.add_handler(MessageHandler(filters.UpdateType.EDITED_MESSAGE, edited_handler), group=-1)
    app.add_handler(ChatMemberHandler(my_chat_member_handler, ChatMemberHandler.MY_CHAT_MEMBER))
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("reset", reset_cmd))
    app.add_handler(CommandHandler("groups", groups_cmd))
    app.add_handler(CommandHandler("open", open_cmd))
    app.add_handler(CommandHandler("close", close_cmd))
    app.add_handler(CommandHandler("stop", stop_cmd))
    app.add_handler(CommandHandler("status", status_cmd))
    app.add_handler(CommandHandler("backup", backup_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
