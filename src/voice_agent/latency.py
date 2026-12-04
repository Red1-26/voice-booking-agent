"""The median latency of the agent's answers, read from the timings log (``make latency``).

Over the answered turns of the chosen calls, it prints, for each stage of ``stages.STAGES``, the
median time since the caller stopped talking and the median length of the step that leads to it.
It then prints the median voice-to-voice latency twice: as the agent measured it (until the audio
starts to leave for the browser), and as the caller's browser heard it (from the microphone to the
speaker), which is the figure a caller lives with.

The log holds call ids, stage names and times only, so the report shows nothing anyone said.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from voice_agent.stages import STAGES
from voice_agent.startup import DEFAULT_TIMINGS_PATH

# The step that ends at each stage, starting from the end of the caller's speech.
STEPS: Final = {
    "final_transcript": "speech-to-text: Flux ends the turn",
    "first_token": "Claude: first token of the reply",
    "first_audio": "text-to-speech: first audio",
    "audio_played": "the audio starts to leave for the browser",
}


@dataclass(frozen=True)
class Turn:
    """One answered turn: milliseconds from the end of the caller's speech to each stage."""

    call_id: str
    since_end_of_speech_ms: Mapping[str, int]  # empty when the VAD gave no end of speech

    @property
    def voice_to_voice_ms(self) -> int | None:
        return self.since_end_of_speech_ms.get("audio_played")


@dataclass(frozen=True)
class Timings:
    """What the timings log says about latency."""

    calls: Sequence[str] = ()  # in order of first appearance
    turns: Sequence[Turn] = ()
    # The browser's voice-to-voice measurements: (call id, milliseconds).
    heard_ms: Sequence[tuple[str, int]] = ()
    unreadable_lines: int = 0

    def only(
        self, calls: Collection[str] | None = None, *, without: Collection[str] = ()
    ) -> Timings:
        """These timings restricted to ``calls`` (all of them if None), minus those ``without``."""

        def chosen(call_id: str) -> bool:
            return (calls is None or call_id in calls) and call_id not in without

        return Timings(
            calls=[call_id for call_id in self.calls if chosen(call_id)],
            turns=[turn for turn in self.turns if chosen(turn.call_id)],
            heard_ms=[(call_id, ms) for call_id, ms in self.heard_ms if chosen(call_id)],
            unreadable_lines=self.unreadable_lines,
        )


def _milliseconds(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _record(line: str) -> tuple[str, str, dict[str, object]] | None:
    """A log line's call id, event and fields, or None if it is not a record of the log."""
    try:
        record: Any = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(record, dict):
        return None
    fields = cast(dict[str, object], record)
    call_id, event = fields.get("call_id"), fields.get("event")
    if not isinstance(call_id, str) or not isinstance(event, str):
        return None
    return call_id, event, fields


def _stage_times(value: object) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    times: dict[str, int] = {}
    for stage, ms in cast(dict[object, object], value).items():
        milliseconds = _milliseconds(ms)
        if stage in STAGES and milliseconds is not None:
            times[cast(str, stage)] = milliseconds
    return times


def read_timings(path: Path) -> Timings:
    """Read the timings log; a line it cannot use is counted, not fatal."""
    calls: list[str] = []
    turns: list[Turn] = []
    heard_ms: list[tuple[str, int]] = []
    unreadable = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = _record(line)
        if record is None:
            unreadable += 1
            continue
        call_id, event, fields = record
        if call_id not in calls:
            calls.append(call_id)
        if event == "turn":
            turns.append(Turn(call_id, _stage_times(fields.get("since_end_of_speech_ms"))))
        elif event == "listener_latency":
            ms = _milliseconds(fields.get("voice_to_voice_ms"))
            if ms is None:
                unreadable += 1
            else:
                heard_ms.append((call_id, ms))
    return Timings(calls, turns, heard_ms, unreadable)


def _median(values: Sequence[int]) -> int:
    return round(statistics.median(values))


@dataclass(frozen=True)
class StageLatency:
    """Medians for one stage: time since the caller stopped talking, and its own step."""

    stage: str
    since_end_of_speech_ms: int | None  # None when no turn reached the stage
    step_ms: int | None


def stage_latencies(turns: Sequence[Turn]) -> list[StageLatency]:
    """The medians of each stage after the end of speech, over the turns that have one."""
    timed = [turn.since_end_of_speech_ms for turn in turns if turn.since_end_of_speech_ms]
    latencies: list[StageLatency] = []
    previous = "end_of_speech"  # 0 ms by definition, so absent from since_end_of_speech_ms
    for stage in STAGES[1:]:
        since = [times[stage] for times in timed if stage in times]
        steps = [
            times[stage] - times.get(previous, 0)
            for times in timed
            if stage in times and (previous == "end_of_speech" or previous in times)
        ]
        latencies.append(
            StageLatency(
                stage,
                since_end_of_speech_ms=_median(since) if since else None,
                step_ms=_median(steps) if steps else None,
            )
        )
        previous = stage
    return latencies


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _summary(values: Sequence[int], noun: str) -> str:
    if not values:
        return f"no {noun}"
    spread = f", {min(values)} to {max(values)} ms" if len(values) > 1 else ""
    return f"median {_median(values)} ms ({_count(len(values), noun)}{spread})"


def _ms(value: int | None) -> str:
    return "-" if value is None else f"{value} ms"


def report(timings: Timings, source: Path) -> str:
    """The latency report, as ``make latency`` prints it."""
    timed = [turn for turn in timings.turns if turn.since_end_of_speech_ms]
    lines = [
        f"{_count(len(timings.turns), 'answered turn')} in "
        f"{_count(len(timings.calls), 'call')}, from {source}"
    ]
    if len(timed) < len(timings.turns):
        untimed = len(timings.turns) - len(timed)
        lines.append(f"({_count(untimed, 'turn')} without an end-of-speech time, left out)")
    if timings.unreadable_lines:
        lines.append(f"({_count(timings.unreadable_lines, 'unreadable line')}, skipped)")
    lines += ["", f"  {'stage':<18}{'since the caller stopped':>26}{'its step':>11}"]
    for latency in stage_latencies(timed):
        name = latency.stage.replace("_", " ")
        since, step = _ms(latency.since_end_of_speech_ms), _ms(latency.step_ms)
        lines.append(f"  {name:<18}{since:>26}{step:>11}   {STEPS[latency.stage]}")
    voice_to_voice = [ms for turn in timed if (ms := turn.voice_to_voice_ms) is not None]
    heard = [ms for _, ms in timings.heard_ms]
    lines += [
        "",
        f"Voice to voice, measured by the agent: {_summary(voice_to_voice, 'turn')}",
        f"Voice to voice, as the caller heard it: {_summary(heard, 'browser measurement')}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make latency",
        description="The median latency of the agent's answers, from the timings log.",
    )
    parser.add_argument(
        "--log", type=Path, default=DEFAULT_TIMINGS_PATH, help="default: %(default)s"
    )
    parser.add_argument(
        "--call", action="append", default=[], metavar="CALL_ID", help="only this call (repeatable)"
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="CALL_ID",
        help="leave this call out (repeatable)",
    )
    args = parser.parse_args(argv)
    log: Path = args.log
    keep: list[str] = args.call
    leave_out: list[str] = args.exclude
    try:
        timings = read_timings(log)
    except FileNotFoundError:
        print(f"No timings log at {log}: make a call with `make dev` first.", file=sys.stderr)
        return 1
    for call_id in sorted({*keep, *leave_out} - set(timings.calls)):
        print(f"Warning: no call {call_id} in {log}.", file=sys.stderr)
    chosen = timings.only(keep or None, without=leave_out)
    if not chosen.turns:
        print("No answered turn to measure in the chosen calls.", file=sys.stderr)
        return 1
    print(report(chosen, log))
    return 0


if __name__ == "__main__":
    sys.exit(main())
