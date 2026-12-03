"""Tests for the five-minute cap on calls."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from voice_agent.call_limit import MAX_CALL_SECONDS, CallLimit, enforce_call_limit


class FakeTime:
    """A clock that moves only when the code under test sleeps or does something slow."""

    def __init__(self) -> None:
        self.now = 0.0
        self.events: list[tuple[str, float]] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds

    def action(self, name: str, takes: float = 0.0) -> Callable[[], Awaitable[None]]:
        async def act() -> None:
            self.events.append((name, self.now))
            self.now += takes

        return act


def run_limit(limit: CallLimit, fake: FakeTime, goodbye_takes: float = 0.0) -> None:
    goodbye = fake.action("goodbye", takes=goodbye_takes)
    asyncio.run(
        enforce_call_limit(
            limit, goodbye, fake.action("hang_up"), clock=fake.clock, sleep=fake.sleep
        )
    )


def test_calls_are_capped_at_five_minutes() -> None:
    assert MAX_CALL_SECONDS == 300
    assert CallLimit().max_seconds == MAX_CALL_SECONDS


def test_the_goodbye_comes_first_and_the_hang_up_lands_on_the_limit() -> None:
    fake = FakeTime()
    run_limit(CallLimit(), fake)
    assert fake.events == [("goodbye", 285.0), ("hang_up", 300.0)]


def test_a_slow_goodbye_does_not_push_the_hang_up_back() -> None:
    fake = FakeTime()
    run_limit(CallLimit(), fake, goodbye_takes=5.0)
    assert fake.events == [("goodbye", 285.0), ("hang_up", 300.0)]


def test_with_real_timers_the_order_holds() -> None:
    events: list[str] = []

    async def goodbye() -> None:
        events.append("goodbye")

    async def hang_up() -> None:
        events.append("hang_up")

    limit = CallLimit(max_seconds=0.05, goodbye_lead_seconds=0.02)
    asyncio.run(enforce_call_limit(limit, goodbye, hang_up))
    assert events == ["goodbye", "hang_up"]


def test_cancelling_when_the_call_ends_first_does_nothing() -> None:
    events: list[str] = []

    async def goodbye() -> None:
        events.append("goodbye")

    async def hang_up() -> None:
        events.append("hang_up")

    async def call_that_ends_early() -> None:
        watch = asyncio.create_task(enforce_call_limit(CallLimit(), goodbye, hang_up))
        await asyncio.sleep(0)
        watch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await watch

    asyncio.run(call_that_ends_early())
    assert events == []


@pytest.mark.parametrize(("max_seconds", "lead"), [(0, 0), (-1, 0), (10, 10), (10, -1)])
def test_inconsistent_limits_are_refused(max_seconds: float, lead: float) -> None:
    with pytest.raises(ValueError, match=r"limit|goodbye"):
        CallLimit(max_seconds=max_seconds, goodbye_lead_seconds=lead)
