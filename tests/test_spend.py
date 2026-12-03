"""Tests for the spending guard: totals that persist, a warning at 80 %, a stop at 100 %."""

from __future__ import annotations

import json
import logging
import os
from decimal import Decimal
from pathlib import Path

import pytest

from voice_agent import spend
from voice_agent.settings import load_settings
from voice_agent.spend import (
    DEFAULT_LEDGER_PATH,
    BudgetExhaustedError,
    BudgetState,
    LedgerError,
    Provider,
    SpendGuard,
    SpendLedger,
)

ROOT = Path(__file__).resolve().parents[1]


def ledger_path(tmp_path: Path) -> Path:
    return tmp_path / "var" / "spend.json"


def make_guard(tmp_path: Path, anthropic: str = "20", deepgram: str = "20") -> SpendGuard:
    budgets = {Provider.ANTHROPIC: Decimal(anthropic), Provider.DEEPGRAM: Decimal(deepgram)}
    return SpendGuard(SpendLedger(ledger_path(tmp_path)), budgets)


def test_a_new_ledger_starts_at_zero_and_writes_nothing(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    assert [spend.spent_usd for spend in guard.snapshot()] == [0, 0]
    guard.ensure_call_allowed()
    assert not ledger_path(tmp_path).exists()


def test_totals_survive_a_restart(tmp_path: Path) -> None:
    make_guard(tmp_path).record(Provider.ANTHROPIC, Decimal("0.25"))
    make_guard(tmp_path).record(Provider.ANTHROPIC, Decimal("0.5"))
    assert make_guard(tmp_path).spend(Provider.ANTHROPIC).spent_usd == Decimal("0.75")


def test_two_processes_add_up(tmp_path: Path) -> None:
    # Two ledgers on one file stand for two processes: the agent and a script, say.
    first, second = SpendLedger(ledger_path(tmp_path)), SpendLedger(ledger_path(tmp_path))
    first.add(Provider.ANTHROPIC, Decimal("0.25"))
    second.add(Provider.ANTHROPIC, Decimal("0.5"))
    first.add(Provider.DEEPGRAM, Decimal("0.1"))
    assert second.totals() == {
        Provider.ANTHROPIC: Decimal("0.75"),
        Provider.DEEPGRAM: Decimal("0.1"),
    }


def test_a_budget_used_up_by_another_process_blocks_new_calls(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, deepgram="1")
    guard.ensure_call_allowed()
    SpendLedger(ledger_path(tmp_path)).add(Provider.DEEPGRAM, Decimal("1.5"))
    with pytest.raises(BudgetExhaustedError):
        guard.ensure_call_allowed()


def test_a_ledger_locked_for_too_long_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = SpendLedger(ledger_path(tmp_path))
    ledger.add(Provider.ANTHROPIC, Decimal("0.01"))
    monkeypatch.setattr(spend, "LOCK_TIMEOUT_SECONDS", 0.05)
    # Another holder of the lock, as a stuck process would be.
    holder = os.open(ledger_path(tmp_path).with_name("spend.json.lock"), os.O_RDWR)
    try:
        assert spend._try_lock(holder)  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(LedgerError, match="locked by another process"):
            ledger.add(Provider.ANTHROPIC, Decimal("0.01"))
    finally:
        spend._unlock(holder)  # pyright: ignore[reportPrivateUsage]
        os.close(holder)
    assert ledger.add(Provider.ANTHROPIC, Decimal("0.01")) == Decimal("0.02")


def test_the_ledger_stores_exact_decimal_strings(tmp_path: Path) -> None:
    make_guard(tmp_path).record(Provider.DEEPGRAM, Decimal("0.0078"))
    document = json.loads(ledger_path(tmp_path).read_text(encoding="utf-8"))
    assert document["version"] == 1
    assert document["totals_usd"] == {"anthropic": "0", "deepgram": "0.0078"}
    assert not list(ledger_path(tmp_path).parent.glob("*.tmp"))


def test_warns_once_when_a_budget_reaches_80_percent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    guard = make_guard(tmp_path, anthropic="10")
    with caplog.at_level(logging.WARNING, logger="voice_agent.spend"):
        assert guard.record(Provider.ANTHROPIC, Decimal("7.99")).state is BudgetState.OK
        assert guard.record(Provider.ANTHROPIC, Decimal("0.01")).state is BudgetState.WARNING
        assert guard.record(Provider.ANTHROPIC, Decimal("0.5")).state is BudgetState.WARNING
    warnings = [record.getMessage() for record in caplog.records]
    assert warnings == ["Budget warning: anthropic has spent $8.0000 of its $10.00 budget (80%)."]
    # A warning does not stop anything.
    guard.ensure_call_allowed()


def test_refuses_new_calls_once_any_budget_is_used_up(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    guard = make_guard(tmp_path, deepgram="1")
    with caplog.at_level(logging.ERROR, logger="voice_agent.spend"):
        assert guard.record(Provider.DEEPGRAM, Decimal(1)).state is BudgetState.EXHAUSTED
    assert "New calls are refused" in caplog.text
    # Anthropic still has its whole budget: one exhausted provider is enough to refuse.
    with pytest.raises(BudgetExhaustedError) as caught:
        guard.ensure_call_allowed()
    assert caught.value.spend.provider is Provider.DEEPGRAM
    message = str(caught.value)
    assert "deepgram has spent $1.0000 of its $1.00 budget (100%)" in message
    assert "Raise DEEPGRAM_BUDGET_USD in .env" in message
    assert "spend.json" in message


def test_the_refusal_survives_a_restart(tmp_path: Path) -> None:
    make_guard(tmp_path, anthropic="1").record(Provider.ANTHROPIC, Decimal("1.2"))
    with pytest.raises(BudgetExhaustedError):
        make_guard(tmp_path, anthropic="1").ensure_call_allowed()


def test_raising_the_budget_allows_calls_again(tmp_path: Path) -> None:
    make_guard(tmp_path, anthropic="1").record(Provider.ANTHROPIC, Decimal("1.2"))
    make_guard(tmp_path, anthropic="2").ensure_call_allowed()


def test_startup_reports_budgets_above_80_percent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    make_guard(tmp_path, anthropic="10").record(Provider.ANTHROPIC, Decimal(9))
    guard = make_guard(tmp_path, anthropic="10")
    with caplog.at_level(logging.WARNING, logger="voice_agent.spend"):
        guard.log_state()
    assert "Budget warning: anthropic has spent $9.0000" in caplog.text


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "{}",
        '{"version": 2, "totals_usd": {"anthropic": "0", "deepgram": "0"}}',
        '{"version": 1, "totals_usd": {"anthropic": "0"}}',
        '{"version": 1, "totals_usd": {"anthropic": "ten", "deepgram": "0"}}',
        '{"version": 1, "totals_usd": {"anthropic": "-1", "deepgram": "0"}}',
        '{"version": 1, "totals_usd": {"anthropic": "NaN", "deepgram": "0"}}',
    ],
)
def test_an_unreadable_ledger_blocks_every_call(tmp_path: Path, content: str) -> None:
    path = ledger_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    with pytest.raises(LedgerError, match="delete it to count from zero"):
        SpendLedger(path)


def test_a_cost_cannot_be_negative(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="negative"):
        make_guard(tmp_path).record(Provider.ANTHROPIC, Decimal("-0.01"))


def test_every_provider_needs_a_positive_budget(tmp_path: Path) -> None:
    ledger = SpendLedger(ledger_path(tmp_path))
    with pytest.raises(ValueError, match="no budget"):
        SpendGuard(ledger, {Provider.ANTHROPIC: Decimal(20)})
    with pytest.raises(ValueError, match="positive"):
        SpendGuard(ledger, {Provider.ANTHROPIC: Decimal(20), Provider.DEEPGRAM: Decimal(0)})


def test_budgets_come_from_the_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("VOICE_AGENT_ANTHROPIC_API_KEY", "fake-anthropic-key-for-tests")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "fake-deepgram-key-for-tests")
    monkeypatch.setenv("ANTHROPIC_BUDGET_USD", "3")
    monkeypatch.delenv("DEEPGRAM_BUDGET_USD", raising=False)
    guard = SpendGuard.from_settings(load_settings(None), SpendLedger(ledger_path(tmp_path)))
    assert guard.spend(Provider.ANTHROPIC).budget_usd == Decimal(3)
    assert guard.spend(Provider.DEEPGRAM).budget_usd == Decimal(20)


def test_the_ledger_lives_in_a_git_ignored_folder() -> None:
    assert DEFAULT_LEDGER_PATH.parts[0] == "var"
    assert "var/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
