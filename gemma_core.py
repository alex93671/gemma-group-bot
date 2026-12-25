"""Pure decision logic for the Gemma group bot (no Telegram imports, unit-testable)."""
from __future__ import annotations

import re
from dataclasses import dataclass

# «جما» as a standalone word (Persian punctuation counts as a boundary),
# or "Gemma" as a standalone Latin word.
_NAME_RE = re.compile(
    r"(?:^|[\s،,.!?؟:؛()«»\"'’\-])جما(?=$|[\s،,.!?؟:؛()«»\"'’\-])"
    r"|\bgemma\b",
    re.IGNORECASE,
)


def is_trigger(text: str, *, bot_username: str | None = None,
               reply_to_bot: bool = False) -> bool:
    """True when a group message calls the bot: reply to it, @mention, or name."""
    if reply_to_bot:
        return True
    if not text:
        return False
    if bot_username and f"@{bot_username}".lower() in text.lower():
        return True
    return bool(_NAME_RE.search(text))


@dataclass(frozen=True)
class Decision:
    archive: bool
    answer: bool
    reason: str


def decide(*, chat_type: str, group_state: str | None, user_id: int,
           owner_ids: set[int], trigger: bool) -> Decision:
    """Gating rules agreed with the owner:

    - Private chat: only the owner is answered; everyone else gets silence.
    - Groups the owner added the bot to (state "open"): answer on trigger.
    - Every other group (state "silent"/unknown): archive only, never answer.
    Everything is archived.
    """
    if chat_type == "private":
        if user_id in owner_ids:
            return Decision(True, True, "owner-private")
        return Decision(True, False, "non-owner-private")
    if group_state == "open":
        if trigger:
            return Decision(True, True, "open-group-trigger")
        return Decision(True, False, "open-group-non-trigger")
    return Decision(True, False, "silent-group")


def group_state_for_add(*, added_by: int | None, owner_ids: set[int]) -> str:
    """A group becomes active only when the owner personally adds the bot."""
    return "open" if added_by in owner_ids else "silent"
