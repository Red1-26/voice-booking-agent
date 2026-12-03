"""List prices of the paid APIs and the estimated cost of each request, in US dollars.

Prices live in ``data/prices.toml``, each with the page it was read from and the day it was
checked. Costs are estimated from what the APIs report (Anthropic token usage) or from what the
app sends (seconds of audio to transcribe, characters to synthesise). Money is ``Decimal``
throughout: prices are parsed as exact decimals, never as floats.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

DEFAULT_PRICES_PATH = Path(__file__).resolve().parents[2] / "data" / "prices.toml"

_PER_MILLION = Decimal(1_000_000)
_PER_THOUSAND = Decimal(1_000)
_SECONDS_PER_MINUTE = Decimal(60)


class PricingError(LookupError):
    """The price list has no entry for a model the app is about to use."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TokenRates(_Frozen):
    """US dollars per million tokens."""

    input: Decimal = Field(ge=0)
    output: Decimal = Field(ge=0)
    cache_write_5m: Decimal = Field(ge=0)
    cache_write_1h: Decimal = Field(ge=0)
    cache_read: Decimal = Field(ge=0)


class AnthropicPrice(TokenRates):
    source: HttpUrl
    checked_on: date
    long_context_threshold_tokens: int = Field(gt=0)
    long_context: TokenRates


class SpeechToTextPrice(_Frozen):
    source: HttpUrl
    checked_on: date
    usd_per_minute: Decimal = Field(ge=0)


class TextToSpeechPrice(_Frozen):
    source: HttpUrl
    checked_on: date
    usd_per_thousand_characters: Decimal = Field(ge=0)


class DeepgramPrices(_Frozen):
    stt: dict[str, SpeechToTextPrice]
    tts: dict[str, TextToSpeechPrice]


class PriceList(_Frozen):
    anthropic: dict[str, AnthropicPrice]
    deepgram: DeepgramPrices

    def llm(self, model: str) -> AnthropicPrice:
        return _lookup(self.anthropic, model, "anthropic")

    def stt(self, model: str) -> SpeechToTextPrice:
        return _lookup(self.deepgram.stt, model, "deepgram.stt")

    def tts(self, pricing: str) -> TextToSpeechPrice:
        return _lookup(self.deepgram.tts, pricing, "deepgram.tts")


def _lookup[T](table: dict[str, T], key: str, section: str) -> T:
    try:
        return table[key]
    except KeyError:
        raise PricingError(f"no price for {key!r} in [{section}] of data/prices.toml") from None


def load_prices(path: Path = DEFAULT_PRICES_PATH) -> PriceList:
    """Load and validate the price list."""
    with path.open("rb") as file:
        return PriceList.model_validate(tomllib.load(file, parse_float=Decimal))


@dataclass(frozen=True)
class TokenUsage:
    """Token counts of one Anthropic response, as its ``usage`` field reports them.

    ``input_tokens`` excludes the prompt tokens read from or written to the prompt cache: the API
    counts those separately.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def __post_init__(self) -> None:
        counts = (
            self.input_tokens,
            self.output_tokens,
            self.cache_read_input_tokens,
            self.cache_creation_input_tokens,
        )
        if min(counts) < 0:
            raise ValueError("token counts cannot be negative")

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens


def llm_cost(usage: TokenUsage, price: AnthropicPrice) -> Decimal:
    """Estimated cost of one Anthropic response.

    A prompt above the long-context threshold bills the whole request at the long-context rates.
    Cache writes are billed at the dearer of the two cache durations, because the usage total
    does not say which one was used: the estimate errs on the expensive side.
    """
    rates: TokenRates = (
        price.long_context if usage.prompt_tokens > price.long_context_threshold_tokens else price
    )
    cache_write = max(rates.cache_write_5m, rates.cache_write_1h)
    per_million = (
        usage.input_tokens * rates.input
        + usage.output_tokens * rates.output
        + usage.cache_read_input_tokens * rates.cache_read
        + usage.cache_creation_input_tokens * cache_write
    )
    return per_million / _PER_MILLION


def stt_cost(audio_seconds: Decimal, price: SpeechToTextPrice) -> Decimal:
    """Estimated cost of streaming ``audio_seconds`` of audio to speech-to-text."""
    if audio_seconds < 0:
        raise ValueError("audio duration cannot be negative")
    return audio_seconds * price.usd_per_minute / _SECONDS_PER_MINUTE


def tts_cost(characters: int, price: TextToSpeechPrice) -> Decimal:
    """Estimated cost of synthesising ``characters`` characters of text."""
    if characters < 0:
        raise ValueError("character count cannot be negative")
    return characters * price.usd_per_thousand_characters / _PER_THOUSAND
