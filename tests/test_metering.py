"""Tests for metering: each paid request is priced and recorded while the call runs."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path

import pytest
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    MetricsFrame,
    TTSSpeakFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.metering import STT_RECORD_STEP_SECONDS, SpendMeter, SpendObserver
from voice_agent.pricing import TokenUsage, load_prices
from voice_agent.spend import (
    BudgetState,
    LedgerError,
    Provider,
    ProviderSpend,
    SpendGuard,
    SpendLedger,
)

ONE_SECOND_OF_AUDIO = b"\0\0" * 16_000  # 16 kHz, mono, 16-bit


class Harness:
    def __init__(self, tmp_path: Path, anthropic: str = "20", deepgram: str = "20") -> None:
        self.ledger = SpendLedger(tmp_path / "var" / "spend.json")
        budgets = {Provider.ANTHROPIC: Decimal(anthropic), Provider.DEEPGRAM: Decimal(deepgram)}
        self.guard = SpendGuard(self.ledger, budgets)
        self.changes: list[ProviderSpend] = []
        self.failures: list[LedgerError] = []

        async def changed(spend: ProviderSpend) -> None:
            self.changes.append(spend)

        async def failed(error: LedgerError) -> None:
            self.failures.append(error)

        self.meter = SpendMeter(
            self.guard, load_prices(), on_budget_change=changed, on_ledger_failure=failed
        )
        self.stt = FrameProcessor(name="stt")
        self.tts = FrameProcessor(name="tts")
        self.observer = SpendObserver(self.meter, stt=self.stt, tts=self.tts)

    def spent(self, provider: Provider) -> Decimal:
        return self.guard.spend(provider).spent_usd

    def push(self, frame: Frame, destination: FrameProcessor, *, first_push: bool = True) -> None:
        source = FrameProcessor(name="source")
        data = FramePushed(
            source, destination, frame, FrameDirection.DOWNSTREAM, 0, first_push=first_push
        )
        asyncio.run(self.observer.on_push_frame(data))


def usage_frame(prompt: int, completion: int, cache_read: int = 0) -> MetricsFrame:
    usage = LLMTokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion + cache_read,
        cache_read_input_tokens=cache_read,
    )
    return MetricsFrame(data=[LLMUsageMetricsData(processor="llm", value=usage)])


def test_a_claude_response_is_priced_from_the_tokens_it_reports(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.push(usage_frame(prompt=1_000, completion=100, cache_read=2_000), harness.tts)
    # 1000 x $0.10 + 100 x $0.50 + 2000 x $0.01, per million tokens.
    assert harness.spent(Provider.ANTHROPIC) == Decimal("0.00017")
    assert harness.spent(Provider.DEEPGRAM) == 0


def test_a_metrics_frame_is_counted_once_however_far_it_travels(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    frame = usage_frame(prompt=1_000, completion=100)
    harness.push(frame, harness.tts)
    harness.push(frame, harness.tts, first_push=False)
    assert harness.spent(Provider.ANTHROPIC) == Decimal("0.00015")


def test_streamed_audio_is_recorded_every_ten_seconds_and_at_the_end(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    second = InputAudioRawFrame(audio=ONE_SECOND_OF_AUDIO, sample_rate=16_000, num_channels=1)
    for _ in range(int(STT_RECORD_STEP_SECONDS) - 1):
        harness.push(second, harness.stt)
    assert harness.spent(Provider.DEEPGRAM) == 0
    harness.push(second, harness.stt)
    # Ten seconds at $0.0078 per minute.
    assert harness.spent(Provider.DEEPGRAM) == Decimal("0.0013")
    harness.push(second, harness.stt)
    asyncio.run(harness.meter.record_pending())
    assert harness.spent(Provider.DEEPGRAM) == Decimal("0.00143")


def test_audio_that_does_not_reach_the_stt_is_not_billed(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    second = InputAudioRawFrame(audio=ONE_SECOND_OF_AUDIO, sample_rate=16_000, num_channels=1)
    harness.push(second, harness.tts)
    asyncio.run(harness.meter.record_pending())
    assert harness.spent(Provider.DEEPGRAM) == 0


def test_text_sent_to_the_tts_is_billed_per_character(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.push(LLMTextFrame(text="a" * 600), harness.tts)
    harness.push(LLMTextFrame(text="b" * 400), harness.tts)
    # The ledger is written once per reply, not once per token.
    assert harness.spent(Provider.DEEPGRAM) == 0
    harness.push(LLMFullResponseEndFrame(), harness.tts)
    # 1000 characters at $0.045 per thousand.
    assert harness.spent(Provider.DEEPGRAM) == Decimal("0.045")


def test_a_spoken_sentence_is_billed_at_once(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.push(TTSSpeakFrame(text="x" * 200), harness.tts)
    assert harness.spent(Provider.DEEPGRAM) == Decimal("0.009")


def test_text_passing_elsewhere_is_not_billed(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.push(LLMTextFrame(text="a" * 600), harness.stt)
    asyncio.run(harness.meter.record_pending())
    assert harness.spent(Provider.DEEPGRAM) == 0


def test_crossing_80_and_100_percent_is_reported_once_each(tmp_path: Path) -> None:
    # Each response costs $0.00015: the budget is crossed on the 4th and the 5th.
    harness = Harness(tmp_path, anthropic="0.00072")
    for _ in range(5):
        harness.push(usage_frame(prompt=1_000, completion=100), harness.tts)
    assert [spend.state for spend in harness.changes] == [
        BudgetState.WARNING,
        BudgetState.EXHAUSTED,
    ]
    assert harness.changes[-1].provider is Provider.ANTHROPIC
    assert harness.meter.exhausted()


def test_a_ledger_that_cannot_be_written_is_reported(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder", encoding="utf-8")
    harness.ledger.path = blocker / "spend.json"
    harness.push(TTSSpeakFrame(text="Bonjour"), harness.tts)
    assert len(harness.failures) == 1
    assert "cannot write" in str(harness.failures[0])


@pytest.mark.parametrize(("rate", "channels"), [(16_000, 1), (48_000, 2)])
def test_audio_duration_follows_the_format(tmp_path: Path, rate: int, channels: int) -> None:
    harness = Harness(tmp_path)
    frame = InputAudioRawFrame(
        audio=b"\0\0" * rate * channels, sample_rate=rate, num_channels=channels
    )
    harness.push(frame, harness.stt)
    asyncio.run(harness.meter.record_pending())
    # One second at $0.0078 per minute.
    assert harness.spent(Provider.DEEPGRAM) == Decimal("0.00013")


def test_a_call_that_starts_in_warning_does_not_warn_again(tmp_path: Path) -> None:
    budgets = {Provider.ANTHROPIC: Decimal(1), Provider.DEEPGRAM: Decimal(20)}
    guard = SpendGuard(SpendLedger(tmp_path / "spend.json"), budgets)
    guard.record(Provider.ANTHROPIC, Decimal("0.9"))
    changes: list[ProviderSpend] = []

    async def changed(spend: ProviderSpend) -> None:
        changes.append(spend)

    async def failed(error: LedgerError) -> None:
        raise AssertionError(error)

    meter = SpendMeter(guard, load_prices(), on_budget_change=changed, on_ledger_failure=failed)
    asyncio.run(meter.llm_response(TokenUsage(input_tokens=1)))
    assert changes == []
    assert not meter.exhausted()
