"""Meters each call's paid usage into the spending ledger while the call runs.

- Claude: the token counts Anthropic returns with each response, which Pipecat reports in a
  ``MetricsFrame`` (``LLMUsageMetricsData``).
- Deepgram speech-to-text: the seconds of audio streamed to Flux, counted from the audio frames
  the STT receives. Flux bills streamed audio, silences included.
- Deepgram text-to-speech: the characters of text sent to the TTS, counted as they reach it.
  Pipecat's own TTS count is reset when the caller interrupts, which would hide text already
  sent and billed.

Each estimate goes to the ``SpendGuard`` as it happens, so a budget can run out in the middle of
a call; the call then ends (ADR-0002). Audio and text are buffered briefly, so the ledger file
is not rewritten for every 20 ms frame or every token.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import Final

from pipecat.frames.frames import (
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    MetricsFrame,
    TTSSpeakFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameProcessor

from voice_agent.pricing import PriceList, TokenUsage, llm_cost, stt_cost, tts_cost
from voice_agent.providers import CLAUDE_MODEL, DEEPGRAM_STT_MODEL, DEEPGRAM_TTS_PRICING
from voice_agent.spend import BudgetState, LedgerError, Provider, ProviderSpend, SpendGuard

logger = logging.getLogger(__name__)

# Streamed audio is recorded in steps of this many seconds, and at the end of the call.
STT_RECORD_STEP_SECONDS: Final = Decimal(10)

_BYTES_PER_SAMPLE = 2  # 16-bit linear PCM

BudgetChange = Callable[[ProviderSpend], Awaitable[None]]
LedgerFailure = Callable[[LedgerError], Awaitable[None]]


def token_usage(usage: LLMTokenUsage) -> TokenUsage:
    """Pipecat's report of an Anthropic response's usage, in the price list's terms.

    Anthropic reports ``prompt_tokens`` net of the prompt cache, with the cache counts beside it.
    """
    return TokenUsage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens or 0,
        cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
    )


def audio_seconds(frame: InputAudioRawFrame) -> Decimal:
    bytes_per_second = frame.sample_rate * frame.num_channels * _BYTES_PER_SAMPLE
    return Decimal(len(frame.audio)) / Decimal(bytes_per_second)


class SpendMeter:
    """Prices the usage of one call and records it with the ``SpendGuard``."""

    def __init__(
        self,
        guard: SpendGuard,
        prices: PriceList,
        *,
        on_budget_change: BudgetChange,
        on_ledger_failure: LedgerFailure,
    ) -> None:
        self._guard = guard
        self._llm_price = prices.llm(CLAUDE_MODEL)
        self._stt_price = prices.stt(DEEPGRAM_STT_MODEL)
        self._tts_price = prices.tts(DEEPGRAM_TTS_PRICING)
        self._on_budget_change = on_budget_change
        self._on_ledger_failure = on_ledger_failure
        self._states = {spend.provider: spend.state for spend in guard.snapshot()}
        self._stt_seconds = Decimal(0)
        self._tts_characters = 0

    async def llm_response(self, usage: TokenUsage) -> None:
        await self._record(Provider.ANTHROPIC, llm_cost(usage, self._llm_price))

    async def stt_audio(self, seconds: Decimal) -> None:
        self._stt_seconds += seconds
        if self._stt_seconds >= STT_RECORD_STEP_SECONDS:
            await self.record_stt()

    def tts_text(self, text: str) -> None:
        self._tts_characters += len(text)

    async def record_stt(self) -> None:
        if self._stt_seconds:
            seconds, self._stt_seconds = self._stt_seconds, Decimal(0)
            await self._record(Provider.DEEPGRAM, stt_cost(seconds, self._stt_price))

    async def record_tts(self) -> None:
        if self._tts_characters:
            characters, self._tts_characters = self._tts_characters, 0
            await self._record(Provider.DEEPGRAM, tts_cost(characters, self._tts_price))

    async def record_pending(self) -> None:
        """Record what is still buffered: at the end of a call."""
        await self.record_stt()
        await self.record_tts()

    async def _record(self, provider: Provider, cost_usd: Decimal) -> None:
        try:
            spend = self._guard.record(provider, cost_usd)
        except LedgerError as error:
            logger.error("Cannot record spending: %s", error)
            await self._on_ledger_failure(error)
            return
        if spend.state is not self._states[provider]:
            self._states[provider] = spend.state
            await self._on_budget_change(spend)

    def exhausted(self) -> bool:
        return BudgetState.EXHAUSTED in self._states.values()


class SpendObserver(BaseObserver):
    """Feeds the ``SpendMeter`` from the frames reaching the paid services."""

    def __init__(self, meter: SpendMeter, *, stt: FrameProcessor, tts: FrameProcessor) -> None:
        # Every hop is observed: what matters is which frames reach the STT and the TTS.
        super().__init__(observe_every_push=True)  # pyright: ignore[reportUnknownMemberType]
        self._meter = meter
        self._stt = stt
        self._tts = tts

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        if isinstance(frame, MetricsFrame):
            # A metrics frame travels through several processors: count it once.
            if data.first_push:
                for item in frame.data:
                    if isinstance(item, LLMUsageMetricsData):
                        await self._meter.llm_response(token_usage(item.value))
        elif data.destination is self._stt:
            if isinstance(frame, InputAudioRawFrame):
                await self._meter.stt_audio(audio_seconds(frame))
        elif data.destination is self._tts:
            if isinstance(frame, LLMTextFrame):
                self._meter.tts_text(frame.text)
            elif isinstance(frame, TTSSpeakFrame):
                self._meter.tts_text(frame.text)
                await self._meter.record_tts()
            elif isinstance(frame, LLMFullResponseEndFrame):
                await self._meter.record_tts()
