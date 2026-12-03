"""Tests for turn taking: words cut the agent off, backchannels do not."""

from __future__ import annotations

import asyncio

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
)
from pipecat.turns.user_mute import MuteUntilFirstBotCompleteUserMuteStrategy
from pipecat.turns.user_start import BaseUserTurnStartStrategy, ExternalUserTurnStartStrategy
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import MergeMode, StrategyMode

from voice_agent.pipecat_typing import add_event_handler
from voice_agent.turns import (
    MeaningfulWordsUserTurnStartStrategy,
    meaningful_words,
    starts_a_turn,
    user_mute_strategies,
    user_turn_strategies,
    user_turn_strategies_params,
)


@pytest.mark.parametrize(
    "text",
    [
        "Mm-hmm.",
        "Mmh.",
        "Hmm hmm.",
        "Hum.",
        "Euh…",
        "Oui, oui.",
        "D'accord.",
        "D\u2019accord, ok.",  # typographic apostrophe
        "Ouais, voilà.",
        "Ah oui, très bien.",
        "",
    ],
)
def test_backchannels_do_not_cut_the_agent_off(text: str) -> None:
    assert not starts_a_turn(text, bot_speaking=True)


@pytest.mark.parametrize(
    "text",
    [
        "Attendez, j'ai une question.",
        "Non, pas mardi.",
        "Oui, mais le samedi ?",
        "Excusez-moi.",
        "Euh, je voudrais une coupe.",
    ],
)
def test_two_meaningful_words_cut_the_agent_off(text: str) -> None:
    assert starts_a_turn(text, bot_speaking=True)


@pytest.mark.parametrize("text", ["Oui.", "D'accord.", "Mm-hmm.", "Bonjour."])
def test_when_the_agent_is_silent_one_word_is_an_answer(text: str) -> None:
    assert starts_a_turn(text, bot_speaking=False)


def test_silence_starts_nothing() -> None:
    assert not starts_a_turn(" … ", bot_speaking=False)


def test_meaningful_words_keep_apostrophes_and_split_hyphens() -> None:
    assert meaningful_words("Oui, j\u2019ai un rendez-vous, euh, aujourd'hui") == [
        "j'ai",
        "un",
        "rendez",
        "vous",
        "aujourd'hui",
    ]


class StrategyProbe:
    """Feeds frames to the strategy and records what it decides."""

    def __init__(self) -> None:
        self.strategy = MeaningfulWordsUserTurnStartStrategy()
        self.events: list[str] = []

        async def started(strategy: BaseUserTurnStartStrategy, params: object) -> None:
            self.events.append("turn started")

        async def reset(strategy: BaseUserTurnStartStrategy) -> None:
            self.events.append("aggregation reset")

        add_event_handler(self.strategy, "on_user_turn_started", started)
        add_event_handler(self.strategy, "on_reset_aggregation", reset)

    def feed(self, *frames: Frame) -> list[str]:
        async def run() -> None:
            for frame in frames:
                await self.strategy.process_frame(frame)

        self.events.clear()
        asyncio.run(run())
        return list(self.events)


def interim(text: str) -> InterimTranscriptionFrame:
    return InterimTranscriptionFrame(text=text, user_id="caller", timestamp="")


def final(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="caller", timestamp="")


def test_a_backchannel_during_the_agent_turn_is_dropped() -> None:
    probe = StrategyProbe()
    events = probe.feed(BotStartedSpeakingFrame(), interim("Mm-hmm"), final("Mm-hmm."))
    assert events == ["aggregation reset", "aggregation reset"]


def test_a_real_interruption_starts_a_turn_as_soon_as_the_words_arrive() -> None:
    probe = StrategyProbe()
    events = probe.feed(BotStartedSpeakingFrame(), interim("Attendez"), interim("Attendez, je"))
    assert events == ["aggregation reset", "turn started"]


def test_one_word_is_enough_once_the_agent_has_stopped() -> None:
    probe = StrategyProbe()
    assert probe.feed(BotStartedSpeakingFrame(), BotStoppedSpeakingFrame(), final("Oui.")) == [
        "turn started"
    ]


def test_after_cutting_the_agent_off_one_word_is_enough() -> None:
    probe = StrategyProbe()
    probe.feed(BotStartedSpeakingFrame())
    asyncio.run(probe.strategy.handle_user_turn_started())
    assert probe.feed(interim("Oui")) == ["turn started"]


def test_flux_proposes_the_turns_and_the_words_must_agree() -> None:
    strategies = user_turn_strategies()
    params = user_turn_strategies_params()
    assert [type(s) for s in strategies.start or []] == [
        ExternalUserTurnStartStrategy,
        MeaningfulWordsUserTurnStartStrategy,
    ]
    assert [type(s) for s in strategies.stop or []] == [ExternalUserTurnStopStrategy]
    assert params.start_mode is StrategyMode.ALL
    # Our lists replace the ones Flux recommends instead of extending them.
    assert params.start_merge_mode is MergeMode.REPLACE
    assert params.stop_merge_mode is MergeMode.REPLACE


def test_the_greeting_cannot_be_interrupted() -> None:
    assert [type(s) for s in user_mute_strategies()] == [MuteUntilFirstBotCompleteUserMuteStrategy]
