"""Tests for the latency report (make latency).

The timings logs here are written by the app's own TurnTimer, so the report reads the format the
agent writes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from voice_agent.latency import StageLatency, main, read_timings, report, stage_latencies
from voice_agent.timing import JsonLinesLog, TurnTimer

# Step lengths in seconds: speech-to-text, Claude, text-to-speech, transport.
Steps = tuple[float, float, float, float]


def write_call(log: JsonLinesLog, call_id: str, turns: list[Steps], heard_ms: list[int]) -> None:
    """A call as the agent logs it: its answered turns, then the browser's measurements."""
    log.write({"event": "call_started", "call_id": call_id})
    timer = TurnTimer(log, call_id)
    for index, (to_transcript, to_token, to_audio, to_playback) in enumerate(turns):
        at = 1_000.0 + 30 * index  # the caller stops talking
        timer.user_started_speaking()
        timer.user_stopped_speaking(at)
        timer.final_transcript(at := at + to_transcript)
        timer.reply_started()
        timer.first_token(at := at + to_token)
        timer.first_audio(at := at + to_audio)
        timer.audio_played(at + to_playback)
    for ms in heard_ms:
        log.write({"event": "listener_latency", "call_id": call_id, "voice_to_voice_ms": ms})
    log.write({"event": "call_ended", "call_id": call_id, "reason": "caller_hung_up"})


@pytest.fixture
def log_path(tmp_path: Path) -> Path:
    path = tmp_path / "timings.jsonl"
    log = JsonLinesLog(path)
    turns: list[Steps] = [(0.5, 0.3, 0.2, 0.0), (0.7, 0.5, 0.2, 0.0), (0.6, 0.4, 0.2, 0.01)]
    write_call(log, "call-a", turns, heard_ms=[1_500, 1_700])
    write_call(log, "call-b", [(0.3, 2.0, 0.3, 0.0)], heard_ms=[])
    return path


def test_each_stage_gets_its_median_since_the_end_of_speech_and_of_its_step(
    log_path: Path,
) -> None:
    timings = read_timings(log_path).only({"call-a"})
    assert stage_latencies(timings.turns) == [
        StageLatency("final_transcript", since_end_of_speech_ms=600, step_ms=600),
        StageLatency("first_token", since_end_of_speech_ms=1_000, step_ms=400),
        StageLatency("first_audio", since_end_of_speech_ms=1_200, step_ms=200),
        StageLatency("audio_played", since_end_of_speech_ms=1_210, step_ms=0),
    ]


def test_the_report_gives_both_voice_to_voice_medians(log_path: Path) -> None:
    text = report(read_timings(log_path).only({"call-a"}), log_path)
    assert text.startswith("3 answered turns in 1 call, from ")
    assert "measured by the agent: median 1210 ms (3 turns, 1000 to 1400 ms)" in text
    assert "as the caller heard it: median 1600 ms (2 browser measurements, 1500 to 1700 ms)" in (
        text
    )


def test_a_call_can_be_chosen_or_left_out(log_path: Path) -> None:
    timings = read_timings(log_path)
    assert timings.calls == ["call-a", "call-b"]
    assert [turn.call_id for turn in timings.only(without={"call-a"}).turns] == ["call-b"]
    assert [turn.call_id for turn in timings.only({"call-b"}).turns] == ["call-b"]
    assert timings.only({"call-b"}).heard_ms == []
    assert len(timings.only().turns) == 4


def test_a_turn_without_an_end_of_speech_is_counted_but_not_timed(tmp_path: Path) -> None:
    path = tmp_path / "timings.jsonl"
    timer = TurnTimer(JsonLinesLog(path), "call-c")
    # No VAD verdict: the turn is logged without its latency.
    timer.final_transcript(1_000.5)
    timer.reply_started()
    timer.first_token(1_001.0)
    timer.audio_played(1_001.5)
    timings = read_timings(path)
    [turn] = timings.turns
    assert turn.voice_to_voice_ms is None
    text = report(timings, path)
    assert "(1 turn without an end-of-speech time, left out)" in text
    assert "measured by the agent: no turn" in text


def test_lines_the_report_cannot_use_are_skipped_and_counted(log_path: Path) -> None:
    with log_path.open("a", encoding="utf-8") as file:
        file.write("not json\n")
        file.write('{"event": "turn"}\n')  # no call id
        file.write('{"event": "listener_latency", "call_id": "call-a", "voice_to_voice_ms": "1"}\n')
        file.write("\n")
    timings = read_timings(log_path)
    assert timings.unreadable_lines == 3
    assert len(timings.turns) == 4
    assert "(3 unreadable lines, skipped)" in report(timings, log_path)


def test_make_latency_prints_the_report_and_names_unknown_calls(
    log_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--log", str(log_path), "--exclude", "call-b", "--exclude", "no-such-call"]) == 0
    out, err = capsys.readouterr()
    assert out.startswith("3 answered turns in 1 call")
    assert err == f"Warning: no call no-such-call in {log_path}.\n"


def test_make_latency_without_a_log_says_how_to_get_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--log", str(tmp_path / "missing.jsonl")]) == 1
    assert "make dev" in capsys.readouterr().err


def test_make_latency_with_every_call_left_out_says_so(
    log_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--log", str(log_path), "--call", "call-a", "--exclude", "call-a"]) == 1
    assert "No answered turn" in capsys.readouterr().err
