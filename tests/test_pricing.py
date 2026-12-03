"""Tests for the price list and the cost estimates."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from voice_agent.pricing import (
    DEFAULT_PRICES_PATH,
    PriceList,
    PricingError,
    TokenUsage,
    llm_cost,
    load_prices,
    stt_cost,
    tts_cost,
)
from voice_agent.providers import CLAUDE_MODEL, DEEPGRAM_STT_MODEL, DEEPGRAM_TTS_PRICING


@pytest.fixture(scope="module")
def prices() -> PriceList:
    return load_prices()


def test_every_service_the_agent_uses_has_a_price(prices: PriceList) -> None:
    prices.llm(CLAUDE_MODEL)
    prices.stt(DEEPGRAM_STT_MODEL)
    prices.tts(DEEPGRAM_TTS_PRICING)


def test_every_price_records_its_source_and_date(prices: PriceList) -> None:
    entries = [
        *prices.anthropic.values(),
        *prices.deepgram.stt.values(),
        *prices.deepgram.tts.values(),
    ]
    assert entries
    for entry in entries:
        assert entry.source.scheme == "https"
        assert entry.checked_on <= date.today()


def test_prices_are_exact_decimals(prices: PriceList) -> None:
    assert prices.llm(CLAUDE_MODEL).input == Decimal("0.10")
    assert prices.stt(DEEPGRAM_STT_MODEL).usd_per_minute == Decimal("0.0078")


def test_cost_of_a_typical_turn(prices: PriceList) -> None:
    usage = TokenUsage(input_tokens=2_000, output_tokens=100)
    # 2,000 tokens at $0.10 per million plus 100 tokens at $0.50 per million.
    assert llm_cost(usage, prices.llm(CLAUDE_MODEL)) == Decimal("0.00025")


def test_cache_tokens_are_priced_on_their_own_and_on_the_expensive_side(
    prices: PriceList,
) -> None:
    usage = TokenUsage(cache_read_input_tokens=10_000, cache_creation_input_tokens=10_000)
    # Cache reads at $0.01 per million, cache writes at the 1-hour rate, $0.20 per million.
    assert llm_cost(usage, prices.llm(CLAUDE_MODEL)) == Decimal("0.0021")


def test_long_prompts_switch_the_whole_request_to_long_context_rates(prices: PriceList) -> None:
    haiku = prices.llm(CLAUDE_MODEL)
    threshold = haiku.long_context_threshold_tokens
    at_threshold = TokenUsage(input_tokens=threshold, output_tokens=1_000)
    above = TokenUsage(input_tokens=threshold + 1, output_tokens=1_000)
    assert llm_cost(at_threshold, haiku) == (threshold * Decimal("0.10") + 500) / 1_000_000
    assert llm_cost(above, haiku) == ((threshold + 1) * Decimal("0.50") + 2_500) / 1_000_000


def test_speech_to_text_is_billed_per_second_of_audio(prices: PriceList) -> None:
    flux = prices.stt(DEEPGRAM_STT_MODEL)
    assert stt_cost(Decimal(60), flux) == Decimal("0.0078")
    # A full five-minute call.
    assert stt_cost(Decimal(300), flux) == Decimal("0.039")


def test_text_to_speech_is_billed_per_character(prices: PriceList) -> None:
    flux = prices.tts(DEEPGRAM_TTS_PRICING)
    assert tts_cost(1_000, flux) == Decimal("0.045")
    assert tts_cost(0, flux) == 0


def test_negative_quantities_are_refused(prices: PriceList) -> None:
    with pytest.raises(ValueError, match="negative"):
        stt_cost(Decimal(-1), prices.stt(DEEPGRAM_STT_MODEL))
    with pytest.raises(ValueError, match="negative"):
        tts_cost(-1, prices.tts(DEEPGRAM_TTS_PRICING))
    with pytest.raises(ValueError, match="negative"):
        TokenUsage(output_tokens=-1)


def test_a_model_without_a_price_is_refused(prices: PriceList) -> None:
    with pytest.raises(PricingError, match="claude-unknown"):
        prices.llm("claude-unknown")


def test_a_price_without_a_source_is_rejected(tmp_path: Path) -> None:
    text = DEFAULT_PRICES_PATH.read_text(encoding="utf-8")
    without_source = text.replace('source = "https://deepgram.com/pricing"\n', "", 1)
    assert without_source != text
    path = tmp_path / "prices.toml"
    path.write_text(without_source, encoding="utf-8")
    with pytest.raises(ValidationError, match="source"):
        load_prices(path)
