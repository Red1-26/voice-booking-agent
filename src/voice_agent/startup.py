"""Everything a call needs, loaded and checked once when the app starts.

A missing key, an unpriced model, an invalid salon or an unreadable spending ledger stops the app
before it serves the page, with a message that names the problem and never shows a secret.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from voice_agent.call_limit import CallLimit
from voice_agent.pricing import PriceList, PricingError, load_prices
from voice_agent.prompt import PromptError, SystemPrompt, load_system_prompt
from voice_agent.providers import CLAUDE_MODEL, DEEPGRAM_STT_MODEL, DEEPGRAM_TTS_PRICING
from voice_agent.salon import Salon, load_salon
from voice_agent.settings import DEFAULT_ENV_FILE, Settings, SettingsError, load_settings
from voice_agent.spend import LedgerError, SpendGuard, SpendLedger

DEFAULT_TIMINGS_PATH = Path("logs") / "timings.jsonl"
DEFAULT_RECORDINGS_DIR = Path("recordings")


class StartupError(Exception):
    """The app cannot start. The message says why, without any secret."""


@dataclass(frozen=True)
class CallSetup:
    settings: Settings
    prices: PriceList
    guard: SpendGuard
    salon: Salon
    system_prompt: SystemPrompt
    timings_path: Path
    # Only set with --record: the developer's own test calls (project rules, rule 3).
    recordings_dir: Path | None
    limit: CallLimit

    @property
    def recording(self) -> bool:
        return self.recordings_dir is not None


def load_call_setup(
    *,
    record: bool,
    env_file: Path | None = DEFAULT_ENV_FILE,
    ledger: SpendLedger | None = None,
    timings_path: Path = DEFAULT_TIMINGS_PATH,
    recordings_dir: Path = DEFAULT_RECORDINGS_DIR,
) -> CallSetup:
    """Load and check the settings, prices, salon, prompt and ledger, or raise ``StartupError``."""
    try:
        settings = load_settings(env_file)
        prices = load_prices()
        # Fail now rather than at the first request of the first call.
        prices.llm(CLAUDE_MODEL)
        prices.stt(DEEPGRAM_STT_MODEL)
        prices.tts(DEEPGRAM_TTS_PRICING)
        salon = load_salon()
        system_prompt = load_system_prompt(salon)
        guard = SpendGuard.from_settings(settings, ledger or SpendLedger())
    except (
        SettingsError,
        PricingError,
        PromptError,
        LedgerError,
        ValidationError,
        OSError,
    ) as error:
        raise StartupError(str(error)) from None
    return CallSetup(
        settings=settings,
        prices=prices,
        guard=guard,
        salon=salon,
        system_prompt=system_prompt,
        timings_path=timings_path,
        recordings_dir=recordings_dir if record else None,
        limit=CallLimit(),
    )
