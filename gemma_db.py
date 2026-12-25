"""SQLite memory for the Gemma group bot.

Replaces the old history.json. Everything lives in one file (gemma.db):

- messages:   full archive of every message the bot can see, with numeric
              user IDs, names, usernames, chat id/title, timestamps,
              reply_to and media file_ids. Silent groups are archived too.
- exchanges:  question/answer pairs per person (the model's own memory of
              each person, kept separate by numeric ID). Thinking is never
              stored, only the final answer.
- users:      one row per person (name/username + a small memory note).
- groups:     open/silent state per group + a rolling extractive summary.

Context assembly keeps the SAME total budget as the private version
(100 turns / 120000 chars): system prompt + group summary + the asker's
own conversation + recent group messages WITH speaker names + recalled
archive snippets (FTS5) + the current question.
"""
from __future__ import annotations

import os
import re
import sqlite3
import threading
import time

MAX_CONTEXT_CHARS = 120000   # same budget as the private version
HISTORY_TURNS = 100          # same turn cap as the private version
RECENT_GROUP_MESSAGES = 50
SUMMARY_EVERY = 200          # archive messages between summary refreshes
SUMMARY_MAX_CHARS = 6000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY,
    name TEXT, username TEXT, memory TEXT DEFAULT '',
    first_seen REAL, last_seen REAL
);
CREATE TABLE IF NOT EXISTS groups (
    chat_id INTEGER PRIMARY KEY,
    title TEXT, state TEXT DEFAULT 'silent', added_by INTEGER,
    summary TEXT DEFAULT '', summary_upto INTEGER DEFAULT 0,
    created REAL, updated REAL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL, message_id INTEGER NOT NULL,
    user_id INTEGER, sender_name TEXT, username TEXT,
    role TEXT DEFAULT 'user',
    text TEXT DEFAULT '', caption TEXT DEFAULT '',
    media_type TEXT, file_id TEXT,
    reply_to_message_id INTEGER, ts REAL, edited_ts REAL,
    UNIQUE(chat_id, message_id)
);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
CREATE INDEX IF NOT EXISTS idx_messages_user ON messages(user_id, id);
CREATE TABLE IF NOT EXISTS exchanges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL, user_id INTEGER NOT NULL,
    question_message_id INTEGER, question TEXT, answer TEXT, ts REAL
);
CREATE INDEX IF NOT EXISTS idx_exchanges_person ON exchanges(user_id, chat_id, id);
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    text, caption, sender_name, tokenize='unicode61'
);
"""


class GemmaDB:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        self.dirty = False  # set on writes; the backup task watches this

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- users / groups ----------------------------------------------------
    def touch_user(self, user_id: int, name: str | None, username: str | None) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO users(user_id,name,username,first_seen,last_seen) VALUES(?,?,?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET name=excluded.name, "
                "username=excluded.username, last_seen=excluded.last_seen",
                (user_id, name, username, now, now))
            self._conn.commit()
        self.dirty = True

    def set_group(self, chat_id: int, title: str | None, state: str,
                  added_by: int | None = None) -> str | None:
        """Create/update a group; returns the previous state (None if new)."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT state FROM groups WHERE chat_id=?", (chat_id,)).fetchone()
            prev = row["state"] if row else None
            self._conn.execute(
                "INSERT INTO groups(chat_id,title,state,added_by,created,updated) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(chat_id) DO UPDATE SET title=COALESCE(excluded.title,title), "
                "state=excluded.state, added_by=COALESCE(excluded.added_by,added_by), "
                "updated=excluded.updated",
                (chat_id, title, state, added_by, now, now))
            self._conn.commit()
        self.dirty = True
        return prev

    def ensure_group(self, chat_id: int, title: str | None) -> str:
        """Register an unknown group as silent; return its state."""
        with self._lock:
            row = self._conn.execute(
                "SELECT state FROM groups WHERE chat_id=?", (chat_id,)).fetchone()
            if row:
                if title:
                    self._conn.execute(
                        "UPDATE groups SET title=? WHERE chat_id=?", (title, chat_id))
                    self._conn.commit()
                return row["state"]
        self.set_group(chat_id, title, "silent")
        return "silent"

    def group_state(self, chat_id: int) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT state FROM groups WHERE chat_id=?", (chat_id,)).fetchone()
        return row["state"] if row else None

    def list_groups(self) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(
                "SELECT chat_id,title,state,added_by FROM groups ORDER BY updated DESC"
            ).fetchall()

    # -- archive -----------------------------------------------------------
    def archive_message(self, *, chat_id: int, message_id: int, user_id: int | None,
                        sender_name: str | None = None, username: str | None = None,
                        role: str = "user", text: str = "", caption: str = "",
                        media_type: str | None = None, file_id: str | None = None,
                        reply_to_message_id: int | None = None,
                        ts: float | None = None, edited: bool = False) -> None:
        """Insert a message, or update it in place when it was edited."""
        ts = ts or time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM messages WHERE chat_id=? AND message_id=?",
                (chat_id, message_id)).fetchone()
            if row:
                self._conn.execute(
                    "UPDATE messages SET text=?, caption=?, edited_ts=? WHERE id=?",
                    (text, caption, ts if edited else None, row["id"]))
                self._conn.execute(
                    "UPDATE messages_fts SET text=?, caption=? WHERE rowid=?",
                    (text, caption, row["id"]))
            else:
                cur = self._conn.execute(
                    "INSERT INTO messages(chat_id,message_id,user_id,sender_name,username,"
                    "role,text,caption,media_type,file_id,reply_to_message_id,ts) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (chat_id, message_id, user_id, sender_name, username, role,
                     text, caption, media_type, file_id, reply_to_message_id, ts))
                self._conn.execute(
                    "INSERT INTO messages_fts(rowid,text,caption,sender_name) VALUES(?,?,?,?)",
                    (cur.lastrowid, text, caption, sender_name or ""))
            self._conn.commit()
        self.dirty = True
        if not edited:
            self._maybe_refresh_summary(chat_id)

    def get_message(self, chat_id: int, message_id: int) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM messages WHERE chat_id=? AND message_id=?",
                (chat_id, message_id)).fetchone()

    def recent_group_messages(self, chat_id: int, limit: int = RECENT_GROUP_MESSAGES):
        with self._lock:
            rows = self._conn.execute(
                "SELECT sender_name,username,user_id,text,caption,media_type,ts "
                "FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT ?",
                (chat_id, limit)).fetchall()
        return list(reversed(rows))

    def search_archive(self, chat_id: int, query_text: str, limit: int = 8):
        """FTS5 recall: older messages matching the question's keywords."""
        words = [w for w in re.findall(r"[\w؀-ۿ]{3,}", query_text or "")
                 if w.lower() not in ("جما", "gemma")]
        if not words:
            return []
        fts_query = " OR ".join(f'"{w}"' for w in words[:12])
        try:
            with self._lock:
                return self._conn.execute(
                    "SELECT m.sender_name,m.text,m.ts FROM messages_fts f "
                    "JOIN messages m ON m.id=f.rowid "
                    "WHERE messages_fts MATCH ? AND m.chat_id=? "
                    "ORDER BY rank LIMIT ?",
                    (fts_query, chat_id, limit)).fetchall()
        except sqlite3.OperationalError:
            return []

    # -- per-person exchanges ----------------------------------------------
    def add_exchange(self, *, chat_id: int, user_id: int, question_message_id: int,
                     question: str, answer: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO exchanges(chat_id,user_id,question_message_id,question,answer,ts) "
                "VALUES(?,?,?,?,?,?)",
                (chat_id, user_id, question_message_id, question, answer, time.time()))
            self._conn.commit()
        self.dirty = True

    def person_exchanges(self, chat_id: int, user_id: int,
                         limit: int = HISTORY_TURNS):
        with self._lock:
            rows = self._conn.execute(
                "SELECT question,answer FROM exchanges WHERE chat_id=? AND user_id=? "
                "ORDER BY id DESC LIMIT ?", (chat_id, user_id, limit)).fetchall()
        return list(reversed(rows))

    def reset_person(self, chat_id: int, user_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM exchanges WHERE chat_id=? AND user_id=?", (chat_id, user_id))
            self._conn.commit()
        self.dirty = True

    def reset_group(self, chat_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM exchanges WHERE chat_id=?", (chat_id,))
            self._conn.execute(
                "UPDATE groups SET summary='', summary_upto=0 WHERE chat_id=?", (chat_id,))
            self._conn.commit()
        self.dirty = True

    # -- group summary (extractive, no extra model calls) -------------------
    def _maybe_refresh_summary(self, chat_id: int) -> None:
        with self._lock:
            g = self._conn.execute(
                "SELECT summary,summary_upto FROM groups WHERE chat_id=?",
                (chat_id,)).fetchone()
            if not g:
                return
            rows = self._conn.execute(
                "SELECT id,sender_name,text FROM messages WHERE chat_id=? AND id>? "
                "ORDER BY id", (chat_id, g["summary_upto"])).fetchall()
            if len(rows) < SUMMARY_EVERY:
                return
            # Keep the substantive lines: longer messages, questions, links.
            picked = [r for r in rows
                      if len(r["text"] or "") >= 25 or "؟" in (r["text"] or "")
                      or "http" in (r["text"] or "")]
            picked = picked[-40:]
            digest = "\n".join(
                f"- {r['sender_name'] or '?'}: {(r['text'] or '')[:200]}" for r in picked)
            summary = ((g["summary"] + "\n") if g["summary"] else "") + digest
            summary = summary[-SUMMARY_MAX_CHARS:]
            self._conn.execute(
                "UPDATE groups SET summary=?, summary_upto=? WHERE chat_id=?",
                (summary, rows[-1]["id"], chat_id))
            self._conn.commit()
        self.dirty = True

    def group_summary(self, chat_id: int) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT summary FROM groups WHERE chat_id=?", (chat_id,)).fetchone()
        return (row["summary"] or "") if row else ""

    # -- context assembly ----------------------------------------------------
    def build_context(self, *, chat_id: int, user_id: int, asker_name: str,
                      current_text: str, is_group: bool,
                      reply_to_message_id: int | None = None) -> tuple[str, list[dict]]:
        """Return (context_block, history_turns) within the private budget.

        context_block goes into the system prompt (summary + recent group
        transcript with speaker names + recalled snippets); history_turns
        are the asker's own previous exchanges as user/assistant turns.
        """
        budget = MAX_CONTEXT_CHARS
        parts: list[str] = []

        if is_group:
            summary = self.group_summary(chat_id)
            if summary:
                parts.append("خلاصه بحث‌های قبلی این گروه:\n" + summary)
            recent = self.recent_group_messages(chat_id)
            lines = []
            for r in recent:
                body = (r["text"] or r["caption"] or "").strip()
                if not body and r["media_type"]:
                    body = f"[{r['media_type']}]"
                if body:
                    lines.append(f"{r['sender_name'] or r['user_id']}: {body}")
            if lines:
                parts.append("پیام‌های آخر گروه (با اسم گوینده‌ها):\n" + "\n".join(lines))
            recalled = self.search_archive(chat_id, current_text)
            rec_lines = [f"{r['sender_name'] or '?'}: {(r['text'] or '')[:300]}"
                         for r in recalled if (r["text"] or "").strip()]
            if rec_lines:
                parts.append("از آرشیو گروه (پیام‌های قدیمی مرتبط):\n" + "\n".join(rec_lines))

        if reply_to_message_id:
            replied = self.get_message(chat_id, reply_to_message_id)
            if replied and (replied["text"] or replied["caption"]):
                parts.append(
                    f"پیامی که {asker_name} رویش ریپلای زده "
                    f"(از {replied['sender_name'] or '?'}): "
                    f"{replied['text'] or replied['caption']}")

        context_block = "\n\n".join(parts)
        # Reserve room for the current question and the asker's own turns.
        context_cap = budget // 3 if is_group else 0
        if len(context_block) > context_cap:
            context_block = context_block[-context_cap:]

        turns: list[dict] = []
        used = len(context_block) + len(current_text)
        for ex in reversed(self.person_exchanges(chat_id, user_id)):
            size = len(ex["question"] or "") + len(ex["answer"] or "")
            if used + size > budget and turns:
                break
            turns.append({"role": "assistant", "content": ex["answer"] or ""})
            turns.append({"role": "user", "content": ex["question"] or ""})
            used += size
        turns.reverse()
        return context_block, turns

    # -- backup snapshot -----------------------------------------------------
    def snapshot_to(self, dest_path: str) -> None:
        """Consistent copy of the live DB via the SQLite backup API."""
        with self._lock:
            dest = sqlite3.connect(dest_path)
            try:
                self._conn.backup(dest)
            finally:
                dest.close()
        self.dirty = False


def snapshot_file(src_path: str, dest_path: str) -> None:
    src = sqlite3.connect(src_path)
    try:
        dest = sqlite3.connect(dest_path)
        try:
            src.backup(dest)
        finally:
            dest.close()
    finally:
        src.close()
