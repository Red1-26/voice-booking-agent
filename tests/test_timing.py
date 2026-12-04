"""Tests for the per-turn latency log: five stages, one JSON line per answered turn."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pipecat.clocks.base_clock import BaseClock
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.stages import STAGES
from voice_agent.startup import DEFAULT_TIMINGS_PATH
from voice_agent.timing import (
    JsonLinesLog,
    TimingObserver,
    TurnTimer,
)

ROOT = Path(__file__).resolve().parents[1]

# 2026-12-03 18:00:00 UTC, as seconds since the epoch.
T0 = 1_796_320_800.0


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def answered_turn(timer: TurnTimer, start: float) -> None:
    timer.user_started_speaking()
    timer.user_stopped_speaking(start)
    timer.final_transcript(start + 0.25)
    timer.reply_started()
    timer.first_token(start + 0.6)
    timer.first_token(start + 0.65)
    timer.first_audio(start + 0.8)
    timer.first_audio(start + 0.85)
    timer.audio_played(start + 0.82)


def test_an_answered_turn_writes_its_five_stages(tmp_path: Path) -> None:
    log = tmp_path / "timings.jsonl"
    answered_turn(TurnTimer(JsonLinesLog(log), "call-1"), T0)
    [record] = records(log)
    assert record == {
        "event": "turn",
        "call_id": "call-1",
        "turn": 1,
        "timestamps": {
            "end_of_speech": "2026-12-03T18:00:00.000+00:00",
            "final_transcript": "2026-12-03T18:00:00.250+00:00",
            "first_token": "2026-12-03T18:00:00.600+00:00",
            "first_audio": "2026-12-03T18:00:00.800+00:00",
            "audio_played": "2026-12-03T18:00:00.820+00:00",
        },
        "since_end_of_speech_ms": {
            "final_transcript": 250,
            "first_token": 600,
            "first_audio": 800,
            "audio_played": 820,
        },
        "voice_to_voice_ms": 820,
    }
    assert tuple(record["timestamps"]) == STAGES


def test_turns_are_numbered_within_a_call(tmp_path: Path) -> None:
    log = tmp_path / "timings.jsonl"
    timer = TurnTimer(JsonLinesLog(log), "call-1")
    answered_turn(timer, T0)
    answered_turn(timer, T0 + 10)
    assert [record["turn"] for record in records(log)] == [1, 2]


def test_the_greeting_is_not_a_turn(tmp_path: Path) -> None:
    log = tmp_path / "timings.jsonl"
    timer = TurnTimer(JsonLinesLog(log), "call-1")
    timer.first_audio(T0)
    timer.audio_played(T0 + 0.1)
    assert not log.exists()


def test_an_interrupted_reply_is_not_timed(tmp_path: Path) -> None:
    log = tmp_path / "timings.jsonl"
    timer = TurnTimer(JsonLinesLog(log), "call-1")
    timer.user_stopped_speaking(T0)
    timer.final_transcript(T0 + 0.2)
    timer.reply_started()
    timer.first_token(T0 + 0.5)
    timer.interrupted()
    timer.audio_played(T0 + 0.9)
    assert not log.exists()


def test_the_last_final_transcript_before_the_reply_counts(tmp_path: Path) -> None:
    log = tmp_path / "timings.jsonl"
    timer = TurnTimer(JsonLinesLog(log), "call-1")
    timer.user_stopped_speaking(T0)
    timer.final_transcript(T0 + 0.2)
    timer.final_transcript(T0 + 0.3)
    timer.reply_started()
    timer.final_transcript(T0 + 0.4)
    timer.audio_played(T0 + 1)
    [record] = records(log)
    assert record["since_end_of_speech_ms"]["final_transcript"] == 300


def test_speaking_again_discards_the_earlier_end_of_speech(tmp_path: Path) -> None:
    log = tmp_path / "timings.jsonl"
    timer = TurnTimer(JsonLinesLog(log), "call-1")
    timer.user_stopped_speaking(T0)
    timer.user_started_speaking()
    timer.user_stopped_speaking(T0 + 2)
    timer.reply_started()
    timer.audio_played(T0 + 3)
    assert records(log)[0]["voice_to_voice_ms"] == 1000


def test_without_a_vad_verdict_the_latency_is_unknown(tmp_path: Path) -> None:
    log = tmp_path / "timings.jsonl"
    timer = TurnTimer(JsonLinesLog(log), "call-1")
    timer.reply_started()
    timer.audio_played(T0)
    [record] = records(log)
    assert record["voice_to_voice_ms"] is None
    assert "since_end_of_speech_ms" not in record


class FakeClock(BaseClock):
    def __init__(self, now_ns: int) -> None:
        self.now_ns = now_ns

    def get_time(self) -> int:
        return self.now_ns

    def start(self) -> None:
        pass


def test_the_observer_times_frames_by_their_push_time(tmp_path: Path) -> None:
    log = tmp_path / "timings.jsonl"
    # The pipeline clock reads 5 s when the wall clock reads T0 + 5: it started at T0.
    clock = FakeClock(5_000_000_000)
    observer = TimingObserver(
        TurnTimer(JsonLinesLog(log), "call-1"), clock, wall_clock=lambda: T0 + 5
    )
    stt, llm, tts, output = (FrameProcessor(name=name) for name in ("stt", "llm", "tts", "out"))

    def pushed(
        frame: Frame,
        at_seconds: float,
        source: FrameProcessor = stt,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> FramePushed:
        return FramePushed(
            source=source,
            destination=llm,
            frame=frame,
            direction=direction,
            timestamp=round(at_seconds * 1_000_000_000),
        )

    pushes = [
        pushed(VADUserStartedSpeakingFrame(), 3.0),
        # The VAD decided 0.2 s after the voice stopped, at T0 + 5.2: the voice stopped at 5.0.
        pushed(VADUserStoppedSpeakingFrame(stop_secs=0.2, timestamp=T0 + 5.2), 5.21),
        pushed(TranscriptionFrame(text="Bonjour", user_id="caller", timestamp=""), 5.3),
        pushed(LLMFullResponseStartFrame(), 5.4, llm),
        pushed(LLMTextFrame(text="Bonjour"), 5.6, llm),
        pushed(TTSAudioRawFrame(audio=b"\0\0", sample_rate=24000, num_channels=1), 5.8, tts),
        # Broadcast copies travelling upstream are ignored.
        pushed(BotStartedSpeakingFrame(), 5.81, output, FrameDirection.UPSTREAM),
        pushed(BotStartedSpeakingFrame(), 5.85, output),
    ]

    async def observe() -> None:
        for push in pushes:
            await observer.on_push_frame(push)

    asyncio.run(observe())
    [record] = records(log)
    assert record["since_end_of_speech_ms"] == {
        "final_transcript": 300,
        "first_token": 600,
        "first_audio": 800,
        "audio_played": 850,
    }
    assert record["timestamps"]["end_of_speech"] == "2026-12-03T18:00:05.000+00:00"


def test_an_interruption_frame_discards_the_reply(tmp_path: Path) -> None:
    log = tmp_path / "timings.jsonl"
    observer = TimingObserver(
        TurnTimer(JsonLinesLog(log), "call-1"), FakeClock(1), wall_clock=lambda: T0
    )
    source, destination = FrameProcessor(name="a"), FrameProcessor(name="b")

    async def observe() -> None:
        for frame in (LLMFullResponseStartFrame(), InterruptionFrame(), BotStartedSpeakingFrame()):
            await observer.on_push_frame(
                FramePushed(source, destination, frame, FrameDirection.DOWNSTREAM, 2)
            )

    asyncio.run(observe())
    assert not log.exists()


def test_the_logs_hold_no_speech(tmp_path: Path) -> None:
    log = tmp_path / "timings.jsonl"
    answered_turn(TurnTimer(JsonLinesLog(log), "call-1"), T0)
    assert set(records(log)[0]) == {
        "event",
        "call_id",
        "turn",
        "timestamps",
        "since_end_of_speech_ms",
        "voice_to_voice_ms",
    }


def test_the_logs_live_in_a_git_ignored_folder() -> None:
    assert DEFAULT_TIMINGS_PATH.parts[0] == "logs"
    assert "logs/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
