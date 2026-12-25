"""Single global generation queue: owner first, one active request per person.

The model runs one generation at a time (CPU), so group members wait in a
queue instead of stacking parallel requests. A person who already has a
queued or running request cannot enqueue another one (anti-spam).
"""
from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Job:
    user_id: int
    chat_id: int
    message_id: int
    is_owner: bool
    payload: Any = None
    seq: int = 0


class GenerationQueue:
    def __init__(self) -> None:
        self._waiting: list[Job] = []
        self._running: Job | None = None
        self._seq = itertools.count()
        self._wake = asyncio.Event()

    # -- introspection -----------------------------------------------------
    @property
    def running(self) -> Job | None:
        return self._running

    @property
    def waiting(self) -> list[Job]:
        return list(self._waiting)

    def position_of(self, job: Job) -> int:
        """1-based position among waiting jobs (0 if running/not queued)."""
        try:
            return self._waiting.index(job) + 1
        except ValueError:
            return 0

    def user_busy(self, user_id: int) -> bool:
        if self._running and self._running.user_id == user_id:
            return True
        return any(j.user_id == user_id for j in self._waiting)

    # -- mutation ----------------------------------------------------------
    def enqueue(self, job: Job) -> int | None:
        """Add a job; return its 1-based queue position, or None if the
        person already has a queued/running request. Owner jobs jump
        ahead of all waiting non-owner jobs (but never interrupt the
        generation already running)."""
        if self.user_busy(job.user_id):
            return None
        job.seq = next(self._seq)
        if job.is_owner:
            idx = 0
            while idx < len(self._waiting) and self._waiting[idx].is_owner:
                idx += 1
            self._waiting.insert(idx, job)
        else:
            self._waiting.append(job)
        self._wake.set()
        return self.position_of(job)

    def clear(self) -> list[Job]:
        cleared, self._waiting = self._waiting, []
        return cleared

    async def next_job(self) -> Job:
        """Wait for and pop the next job, marking it running."""
        while not self._waiting:
            self._wake.clear()
            await self._wake.wait()
        job = self._waiting.pop(0)
        self._running = job
        return job

    def finish(self, job: Job) -> None:
        if self._running is job:
            self._running = None
