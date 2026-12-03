"""Per-turn latency: the five stage timestamps of CLAUDE.md, written as JSON lines.

For every turn the agent answers, one line records when each stage happened:

1. ``end_of_speech``: the caller stopped talking. Silero VAD confirms it ``stop_secs`` later,
   so the VAD's verdict time minus ``stop_secs`` is the moment the voice stopped.
2. ``final_transcript``: Deepgram's final transcript of the turn left the STT.
3. ``first_token``: Claude's first text token left the LLM.
4. ``first_audio``: the first synthesised audio left the TTS.
5. ``audio_played``: the transport started sending the reply's audio to the browser.

``voice_to_voice_ms`` is ``audio_played - end_of_speech``. The browser measures its own
version, from what the microphone and the speaker actually carried; see ``web/app.js``.

Observers run behind a queue, so the moment a handler runs is late. Stages are timed with the
pipeline clock reading taken when each frame was pushed, converted to wall-clock time. The logs
hold call ids, stage names and times only: never what anyone said.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from pipecat.clocks.base_clock import BaseClock
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection

STAGES: Final = ("end_of_speech", "final_transcript", "first_token", "first_audio", "audio_played")

_NANOSECONDS = 1_000_000_000


def iso_time(at: float) -> str:
    """A wall-clock time (seconds since the epoch) as ISO 8601 in UTC, to the millisecond."""
    return datetime.fromtimestamp(at, UTC).isoformat(timespec="milliseconds")


def milliseconds(seconds: float) -> int:
    return round(seconds * 1000)


class JsonLinesLog:
    """Appends one JSON object per line, flushed at once so a crash loses nothing."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, record: Mapping[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")


class TurnTimer:
    """Collects the stages of each turn and writes one record per answered turn.

    Times are wall-clock seconds since the epoch.
    """

    def __init__(self, log: JsonLinesLog, call_id: str) -> None:
        self._log = log
        self._call_id = call_id
        self._turns = 0
        self._end_of_speech: float | None = None
        self._final_transcript: float | None = None
        # The stages of the reply in progress, from the moment the LLM starts it.
        self._reply: dict[str, float] | None = None

    def user_started_speaking(self) -> None:
        self._end_of_speech = None

    def user_stopped_speaking(self, at: float) -> None:
        self._end_of_speech = at

    def final_transcript(self, at: float) -> None:
        # A turn can be finalised in several pieces: the last one before the reply counts.
        if self._reply is None:
            self._final_transcript = at

    def reply_started(self) -> None:
        self._reply = {}
        if self._end_of_speech is not None:
            self._reply["end_of_speech"] = self._end_of_speech
        if self._final_transcript is not None:
            self._reply["final_transcript"] = self._final_transcript

    def first_token(self, at: float) -> None:
        if self._reply is not None:
            self._reply.setdefault("first_token", at)

    def first_audio(self, at: float) -> None:
        if self._reply is not None:
            self._reply.setdefault("first_audio", at)

    def audio_played(self, at: float) -> None:
        # The greeting and the goodbye answer no turn: there is no reply to time.
        if self._reply is None:
            return
        self._reply["audio_played"] = at
        self._write(self._reply)
        self._reply = None
        self._end_of_speech = None
        self._final_transcript = None

    def interrupted(self) -> None:
        # The caller spoke before the reply was heard: it will not be.
        self._reply = None

    def _write(self, stages: Mapping[str, float]) -> None:
        self._turns += 1
        start = stages.get("end_of_speech")
        record: dict[str, object] = {
            "event": "turn",
            "call_id": self._call_id,
            "turn": self._turns,
            "timestamps": {stage: iso_time(stages[stage]) for stage in STAGES if stage in stages},
        }
        if start is None:
            # No VAD verdict for this turn: the stages are logged, the latency is unknown.
            record["voice_to_voice_ms"] = None
        else:
            record["since_end_of_speech_ms"] = {
                stage: milliseconds(stages[stage] - start)
                for stage in STAGES[1:]
                if stage in stages
            }
            record["voice_to_voice_ms"] = milliseconds(stages["audio_played"] - start)
        self._log.write(record)


class TimingObserver(BaseObserver):
    """Feeds the ``TurnTimer`` from the frames flowing down the pipeline."""

    def __init__(
        self,
        timer: TurnTimer,
        clock: BaseClock,
        *,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(observe_every_push=False)  # pyright: ignore[reportUnknownMemberType]
        self._timer = timer
        self._clock = clock
        self._wall_clock = wall_clock
        self._clock_origin: float | None = None

    def _wall_time(self, data: FramePushed) -> float:
        """The wall-clock time at which a frame was pushed."""
        if self._clock_origin is None:
            # Both readings are taken now, so the difference is the wall-clock time at which the
            # pipeline clock read zero, however late this handler runs.
            self._clock_origin = self._wall_clock() - self._clock.get_time() / _NANOSECONDS
        return self._clock_origin + data.timestamp / _NANOSECONDS

    async def on_push_frame(self, data: FramePushed) -> None:
        # Frames broadcast both ways (VAD, interruptions, bot speaking) would count twice.
        if data.direction is not FrameDirection.DOWNSTREAM:
            return
        frame = data.frame
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._timer.user_started_speaking()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            # The frame carries the VAD's own verdict time, more exact than its push time.
            self._timer.user_stopped_speaking(frame.timestamp - frame.stop_secs)
        elif isinstance(frame, TranscriptionFrame):
            self._timer.final_transcript(self._wall_time(data))
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._timer.reply_started()
        elif isinstance(frame, LLMTextFrame):
            self._timer.first_token(self._wall_time(data))
        elif isinstance(frame, TTSAudioRawFrame):
            self._timer.first_audio(self._wall_time(data))
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._timer.audio_played(self._wall_time(data))
        elif isinstance(frame, InterruptionFrame):
            self._timer.interrupted()
