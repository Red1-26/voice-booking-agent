"""When the caller's speech starts a turn, and so cuts the agent off.

Deepgram Flux detects turns itself: it proposes the start and the end of each user turn, and
Pipecat's external strategies turn those proposals into decisions. On top of that, a turn may
only start on words. While the agent is talking, it takes two words that are not backchannels:
"mm-hmm", "oui", "d'accord" or "euh" leave it talking, "attendez, une question" stops it. While
it is silent, any word starts the turn, since "oui" is then an answer.

Until the greeting has been heard in full, the caller is muted: the AI disclosure in its first
sentence always gets through (project rules, rule 1).
"""

from __future__ import annotations

import re
from typing import Final

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
)
from pipecat.turns.user_mute import BaseUserMuteStrategy, MuteUntilFirstBotCompleteUserMuteStrategy
from pipecat.turns.user_start import BaseUserTurnStartStrategy, ExternalUserTurnStartStrategy
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import (
    StrategyMode,
    UserTurnStrategies,
    UserTurnStrategiesParams,
)

# Meaningful words needed to cut the agent off while it is talking.
INTERRUPTION_MIN_WORDS: Final = 2

# Words that acknowledge what the agent says without asking for the floor.
BACKCHANNELS: Final = frozenset(
    {
        "ah",
        "bah",
        "ben",
        "bien",
        "bon",
        "d'accord",
        "dac",
        "eh",
        "entendu",
        "exactement",
        "hein",
        "oh",
        "ok",
        "okay",
        "oké",
        "oui",
        "ouais",
        "parfait",
        "super",
        "voila",
        "voilà",
    }
)

# Hesitations and murmurs, however Deepgram spells them: mm, mmh, hmm, mhm, hum, euh, heu, uh.
_MURMUR = re.compile(r"[mh]+|h*e+u+h*|h*u+[hm]+")

# A word, apostrophes inside it included ("d'accord", "j'ai"). A hyphen separates spoken
# words: "excusez-moi" is two of them, and "mm-hmm" two murmurs.
_WORD = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*")


def words(text: str) -> list[str]:
    """The words of a transcript, lower-cased, with typographic apostrophes made plain."""
    return [word.lower().replace("\u2019", "'") for word in _WORD.findall(text)]


def meaningful_words(text: str) -> list[str]:
    """The words of a transcript that are neither backchannels nor murmurs."""
    return [
        word for word in words(text) if word not in BACKCHANNELS and not _MURMUR.fullmatch(word)
    ]


def starts_a_turn(text: str, *, bot_speaking: bool) -> bool:
    """Whether what the caller has said so far is enough to start a turn."""
    if bot_speaking:
        return len(meaningful_words(text)) >= INTERRUPTION_MIN_WORDS
    return len(words(text)) >= 1


class MeaningfulWordsUserTurnStartStrategy(BaseUserTurnStartStrategy):
    """Starts a user turn on words, ignoring backchannels while the agent talks.

    Mirrors Pipecat's ``MinWordsUserTurnStartStrategy``, but counts only meaningful words: a
    backchannel is a sign of listening, not a request to speak.
    """

    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType] (untyped **kwargs)
        self._bot_speaking = False

    async def handle_user_turn_started(self) -> None:
        # The turn cut the agent off: until it talks again, one word is enough.
        self._bot_speaking = False

    async def process_frame(self, frame: Frame) -> None:
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        elif isinstance(frame, TranscriptionFrame | InterimTranscriptionFrame):
            if starts_a_turn(frame.text, bot_speaking=self._bot_speaking):
                await self.report_user_turn_started()
            else:
                # Drop the backchannel, so it is not sent to the model with the next turn.
                await self.trigger_reset_aggregation()


def user_turn_strategies() -> UserTurnStrategies:
    """Flux proposes each turn; a turn starts only once the words agree (``StrategyMode.ALL``)."""
    return UserTurnStrategies(
        start=[ExternalUserTurnStartStrategy(), MeaningfulWordsUserTurnStartStrategy()],
        stop=[ExternalUserTurnStopStrategy()],
    )


def user_turn_strategies_params() -> UserTurnStrategiesParams:
    # The lists above replace the ones Flux recommends (the default merge mode), and every
    # start strategy must agree.
    return UserTurnStrategiesParams(start_mode=StrategyMode.ALL)


def user_mute_strategies() -> list[BaseUserMuteStrategy]:
    """The caller cannot interrupt the greeting, which carries the AI disclosure."""
    return [MuteUntilFirstBotCompleteUserMuteStrategy()]
