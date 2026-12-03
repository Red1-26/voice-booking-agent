"""The five-minute cap on every call.

A call that reaches the cap hears a short goodbye and is then hung up, whatever happens: a stuck
pipeline or a caller who keeps talking cannot run up the bill.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

MAX_CALL_SECONDS = 5 * 60.0


@dataclass(frozen=True)
class CallLimit:
    max_seconds: float = MAX_CALL_SECONDS
    # Early enough for the goodbye sentence to be spoken before the hard stop.
    goodbye_lead_seconds: float = 15.0

    def __post_init__(self) -> None:
        if self.max_seconds <= 0:
            raise ValueError("the call limit must be positive")
        if not 0 <= self.goodbye_lead_seconds < self.max_seconds:
            raise ValueError("the goodbye must start between the start of the call and the limit")

    @property
    def goodbye_at(self) -> float:
        """Seconds after the start of the call at which the goodbye starts."""
        return self.max_seconds - self.goodbye_lead_seconds


async def enforce_call_limit(
    limit: CallLimit,
    say_goodbye: Callable[[], Awaitable[None]],
    hang_up: Callable[[], Awaitable[None]],
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Say goodbye, then hang up at the limit, counted from when this coroutine starts.

    Start it as a task when the call begins and cancel it if the call ends first.
    ``say_goodbye`` should only queue the goodbye: the hang-up time is fixed at the start, so a
    goodbye that is still being spoken at the limit is cut off.
    """
    started = clock()
    await sleep(max(0.0, started + limit.goodbye_at - clock()))
    await say_goodbye()
    await sleep(max(0.0, started + limit.max_seconds - clock()))
    await hang_up()
