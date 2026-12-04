"""Stand-ins for everything outside the agent during an end-to-end call (test_e2e_calls.py).

- ``FakeDeepgram``: Deepgram's Flux websocket API, in memory. It answers on the EU host only. Its
  speech-to-text finds the caller's turns from the energy of the audio it receives and gives
  each one the next scripted transcript; its text-to-speech returns a tone, as long as the text.
- ``FakeClaude``: Anthropic's Messages API, replaying recorded replies. It sits under the real
  Anthropic client as its HTTP transport, so the client builds, sends and parses everything.
- ``BrowserCall``: the browser, with a ``Caller`` who says recorded lines into the microphone,
  and a speaker that plays the agent's audio in real time.

The recordings are in ``tests/fixtures``; their ``source`` fields say where they come from.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
import wave
from array import array
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Final, Protocol
from urllib.parse import parse_qs, urlsplit

import httpx2
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from websockets.exceptions import ConnectionClosedOK
from websockets.protocol import State

from voice_agent.pricing import TokenUsage
from voice_agent.providers import CLAUDE_MODEL, DEEPGRAM_EU_HOST

FIXTURES: Final = Path(__file__).parent / "fixtures"

# The caller's audio, as the browser sends it: 16 kHz mono, 16-bit, in 20 ms frames.
CALLER_SAMPLE_RATE: Final = 16_000
FRAME_SECONDS: Final = 0.02

Message = str | bytes


def _json(message: Mapping[str, object]) -> str:
    return json.dumps(message, ensure_ascii=False)


def _samples(audio: bytes) -> array[int]:
    samples = array("h", audio)
    if sys.byteorder == "big":  # linear16 is little-endian
        samples.byteswap()
    return samples


def _dbfs(audio: bytes) -> float:
    """The loudness of 16-bit audio, in dB below full scale."""
    samples = _samples(audio)
    if not samples:
        return -math.inf
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    return 20 * math.log10(max(rms, 1.0) / 32_768)


# --- Recordings -------------------------------------------------------------------------------


@dataclass(frozen=True)
class CallerLine:
    text: str
    audio: bytes  # 16 kHz mono 16-bit PCM

    @property
    def seconds(self) -> float:
        return len(self.audio) / (CALLER_SAMPLE_RATE * 2)


def caller_lines() -> dict[str, CallerLine]:
    """The caller's recorded lines, by name: q1, bc (a backchannel), q2, int (an interruption)."""
    folder = FIXTURES / "caller"
    document = json.loads((folder / "lines.json").read_text(encoding="utf-8"))
    lines: dict[str, CallerLine] = {}
    for name, text in document["lines"].items():
        with wave.open(str(folder / f"{name}.wav")) as clip:
            layout = (clip.getframerate(), clip.getnchannels(), clip.getsampwidth())
            assert layout == (CALLER_SAMPLE_RATE, 1, 2), f"{name}.wav must be 16 kHz mono 16-bit"
            lines[name] = CallerLine(text, clip.readframes(clip.getnframes()))
    return lines


@dataclass(frozen=True)
class RecordedReply:
    question: str
    text: str
    usage: TokenUsage


def recorded_replies() -> list[RecordedReply]:
    """Claude's recorded replies to q1, q2 and int, in that order."""
    document = json.loads((FIXTURES / "claude" / "replies.json").read_text(encoding="utf-8"))
    return [
        RecordedReply(
            question=reply["question"],
            text=reply["text"],
            usage=TokenUsage(
                input_tokens=reply["input_tokens"], output_tokens=reply["output_tokens"]
            ),
        )
        for reply in document["replies"]
    ]


# --- Deepgram ---------------------------------------------------------------------------------


class Session(Protocol):
    """The server side of one Deepgram websocket."""

    def opened(self) -> list[Message]: ...

    def received(self, message: Message) -> tuple[list[Message], bool]:
        """The server's replies to a client message, and whether it then closes the socket."""
        ...


class FakeWebsocket:
    """The client end of one websocket, with the members Pipecat's Deepgram services use."""

    # No HTTP handshake, so no response headers to report.
    response = None

    def __init__(self, session: Session) -> None:
        self.state = State.OPEN
        self._session = session
        self._inbox: asyncio.Queue[Message | None] = asyncio.Queue()
        for message in session.opened():
            self._inbox.put_nowait(message)

    async def send(self, message: Message) -> None:
        if self.state is not State.OPEN:
            raise ConnectionClosedOK(None, None)
        replies, close = self._session.received(message)
        for reply in replies:
            self._inbox.put_nowait(reply)
        if close:
            await self.close()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self.state is State.OPEN:
            self.state = State.CLOSED
            self._inbox.put_nowait(None)

    async def ping(self) -> None:
        if self.state is not State.OPEN:
            raise ConnectionClosedOK(None, None)

    def __aiter__(self) -> FakeWebsocket:
        return self

    async def __anext__(self) -> Message:
        message = await self._inbox.get()
        if message is None:
            self._inbox.put_nowait(None)  # every later read ends too
            raise StopAsyncIteration
        return message


@dataclass(frozen=True)
class DeepgramConnection:
    """A websocket that a Deepgram service opened."""

    url: str
    headers: Mapping[str, str]

    @property
    def host(self) -> str | None:
        return urlsplit(self.url).hostname

    @property
    def path(self) -> str:
        return urlsplit(self.url).path

    @property
    def query(self) -> dict[str, list[str]]:
        return parse_qs(urlsplit(self.url).query)


class TurnScript:
    """What the caller says, turn by turn, as Flux transcribes it."""

    def __init__(self, transcripts: Sequence[str]) -> None:
        self._transcripts = deque(transcripts)
        self.unexpected = 0

    def next(self) -> str:
        if self._transcripts:
            return self._transcripts.popleft()
        self.unexpected += 1
        return ""

    @property
    def remaining(self) -> list[str]:
        return list(self._transcripts)


class FluxListenSession:
    """Flux speech-to-text on one connection: turns found from the energy of the audio.

    A turn starts after 60 ms of sound, reveals one more word of its transcript every 250 ms of
    sound (an Update), and ends after 1.1 s of silence (an EndOfTurn). The caller lines pause
    for up to 0.9 s inside a sentence, which stays one turn.
    """

    SPEECH_DBFS: Final = -45.0
    START_OF_TURN_MS: Final = 60.0
    MS_PER_WORD: Final = 250.0
    END_OF_TURN_SILENCE_MS: Final = 1_100.0

    def __init__(self, script: TurnScript, sample_rate: int) -> None:
        self._script = script
        self._sample_rate = sample_rate
        self._turn_index = -1
        self._sound_ms = 0.0
        self._words: list[str] | None = None  # the turn in progress, if any
        self._revealed = 0
        self._silence_ms = 0.0

    def opened(self) -> list[Message]:
        return [_json({"type": "Connected", "request_id": "fake-flux-listen", "sequence_id": 0})]

    def received(self, message: Message) -> tuple[list[Message], bool]:
        if isinstance(message, bytes):
            return self._audio(message), False
        kind = json.loads(message).get("type")
        if kind == "CloseStream":
            return [], True
        if kind == "ForceEndTurn":
            return self._end_turn(), False
        if kind == "Configure":
            return [_json({"type": "ConfigureSuccess"})], False
        return [], False

    def _audio(self, chunk: bytes) -> list[Message]:
        ms = len(chunk) / 2 / self._sample_rate * 1000
        sound = _dbfs(chunk) > self.SPEECH_DBFS
        if self._words is None:
            self._sound_ms = self._sound_ms + ms if sound else 0.0
            if self._sound_ms < self.START_OF_TURN_MS:
                return []
            self._turn_index += 1
            self._words = self._script.next().split()
            self._revealed = 0
            self._silence_ms = 0.0
            return [self._turn_info("StartOfTurn", "")]
        if not sound:
            self._silence_ms += ms
            return self._end_turn() if self._silence_ms >= self.END_OF_TURN_SILENCE_MS else []
        self._silence_ms = 0.0
        self._sound_ms += ms
        if self._revealed < len(self._words) and self._sound_ms >= (
            (self._revealed + 1) * self.MS_PER_WORD
        ):
            self._revealed += 1
            return [self._turn_info("Update", " ".join(self._words[: self._revealed]))]
        return []

    def _end_turn(self) -> list[Message]:
        if self._words is None:
            return [_json({"type": "Warning", "code": "FORCE_END_TURN_NO_ACTIVE_TURN"})]
        words, self._words = self._words, None
        self._sound_ms = 0.0
        return [self._turn_info("EndOfTurn", " ".join(words), words)]

    def _turn_info(self, event: str, transcript: str, words: Sequence[str] = ()) -> str:
        return _json(
            {
                "type": "TurnInfo",
                "event": event,
                "turn_index": self._turn_index,
                "transcript": transcript,
                "words": [{"word": word, "confidence": 0.98} for word in words],
                "end_of_turn_confidence": 0.9 if event == "EndOfTurn" else 0.0,
                "languages": ["fr"] if transcript else [],
            }
        )


class SpeechLog:
    """What the agent gave Flux to say, turn by turn."""

    def __init__(self) -> None:
        self.spoken: list[str] = []  # turns sent in full (flushed)
        self.cut_off: list[str] = []  # turns interrupted before they were all sent


@cache
def _tone(sample_rate: int) -> bytes:
    """One second of a 400 Hz tone at -12 dBFS: the voice of the fake text-to-speech."""
    amplitude = 0.25 * 32_767
    samples = array(
        "h",
        (
            round(amplitude * math.sin(2 * math.pi * 400 * n / sample_rate))
            for n in range(sample_rate)
        ),
    )
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


class FluxSpeakSession:
    """Flux text-to-speech on one connection: a tone for each text, as long as the text."""

    CHUNK_SECONDS: Final = 0.1

    def __init__(self, log: SpeechLog, sample_rate: int, ms_per_character: float) -> None:
        self._log = log
        self._sample_rate = sample_rate
        self._ms_per_character = ms_per_character
        self._text: str | None = None  # the turn being synthesised, if any
        self._audio_ms = 0.0
        self._turns = 0

    def opened(self) -> list[Message]:
        return [_json({"type": "Connected", "request_id": "fake-flux-speak"})]

    def received(self, message: Message) -> tuple[list[Message], bool]:
        if isinstance(message, bytes):
            return [_json({"type": "Warning", "code": "UNEXPECTED_BINARY"})], False
        data = json.loads(message)
        kind = data.get("type")
        if kind == "Speak":
            text = str(data.get("text", ""))
            self._text = (self._text or "") + text
            return self._synthesise(text), False
        if kind == "Flush":
            replies: list[Message] = [_json({"type": "Flushed"})]
            if self._text is not None:
                self._log.spoken.append(self._text)
                replies.append(self._end_of_turn("SpeechMetadata", len(self._text)))
            return replies, False
        if kind == "Interrupt":
            if self._text is None:
                return [_json({"type": "Warning", "code": "NO_ACTIVE_SPEECH"})], False
            self._log.cut_off.append(self._text)
            return [self._end_of_turn("SpeechInterrupted", len(self._text))], False
        if kind == "Configure":
            return [_json({"type": "ConfigureSuccess"})], False
        if kind == "Close":
            return [], True
        return [_json({"type": "Warning", "code": "UNKNOWN_MESSAGE"})], False

    def _synthesise(self, text: str) -> list[Message]:
        seconds = len(text) * self._ms_per_character / 1000
        self._audio_ms += seconds * 1000
        audio = bytearray()
        tone = _tone(self._sample_rate)
        remaining = round(seconds * self._sample_rate) * 2
        while remaining > 0:
            piece = tone[:remaining]
            audio += piece
            remaining -= len(piece)
        step = round(self.CHUNK_SECONDS * self._sample_rate) * 2
        return [bytes(audio[start : start + step]) for start in range(0, len(audio), step)]

    def _end_of_turn(self, kind: str, characters: int) -> str:
        self._turns += 1
        message = _json(
            {
                "type": kind,
                "speech_id": f"fake-speech-{self._turns}",
                "audio_duration_ms": round(self._audio_ms),
                "billable_character_count": characters,
            }
        )
        self._text = None
        self._audio_ms = 0.0
        return message


class FakeDeepgram:
    """Deepgram's Flux API: ``connect`` stands in for the websocket client Pipecat uses."""

    def __init__(self, *, transcripts: Sequence[str] = (), ms_per_character: float = 15.0) -> None:
        self.connections: list[DeepgramConnection] = []
        self.refused: list[str] = []
        self.turns = TurnScript(transcripts)
        self.speech = SpeechLog()
        self._ms_per_character = ms_per_character

    async def connect(self, uri: str, **kwargs: Any) -> FakeWebsocket:
        connection = DeepgramConnection(uri, dict(kwargs.get("additional_headers") or {}))
        self.connections.append(connection)
        sample_rate = int(connection.query.get("sample_rate", ["0"])[0])
        if urlsplit(uri).scheme == "wss" and connection.host == DEEPGRAM_EU_HOST:
            if connection.path == "/v2/listen":
                return FakeWebsocket(FluxListenSession(self.turns, sample_rate))
            if connection.path == "/v2/speak":
                return FakeWebsocket(
                    FluxSpeakSession(self.speech, sample_rate, self._ms_per_character)
                )
        self.refused.append(uri)
        raise ConnectionRefusedError(f"the fake Deepgram has no endpoint at {uri}")


# --- Claude -----------------------------------------------------------------------------------


def _api_error(status: int, kind: str, message: str) -> httpx2.Response:
    body = {"type": "error", "error": {"type": kind, "message": message}}
    return httpx2.Response(status, json=body)


def _stream(reply: RecordedReply, number: int) -> bytes:
    """A recorded reply as the Messages API streams it, a few words per text delta."""
    words = reply.text.split(" ")
    pieces = [" ".join(words[start : start + 3]) for start in range(0, len(words), 3)]
    pieces = [piece + " " for piece in pieces[:-1]] + pieces[-1:]
    usage = reply.usage
    events: list[tuple[str, dict[str, object]]] = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": f"msg_fake_{number}",
                    "type": "message",
                    "role": "assistant",
                    "model": CLAUDE_MODEL,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": usage.input_tokens,
                        "output_tokens": 1,
                        "cache_creation_input_tokens": usage.cache_creation_input_tokens,
                        "cache_read_input_tokens": usage.cache_read_input_tokens,
                    },
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        ("ping", {"type": "ping"}),
        *(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": piece},
                },
            )
            for piece in pieces
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": usage.output_tokens},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {_json(data)}\n\n" for name, data in events).encode()


class FakeClaude:
    """Anthropic's Messages API, answering each request with the next recorded reply."""

    def __init__(self, replies: Sequence[RecordedReply], *, api_key: str) -> None:
        self._replies = deque(replies)
        self._api_key = api_key
        self.requests: list[dict[str, Any]] = []
        self.hosts: set[str] = set()
        self.http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(self._answer))

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        self.hosts.add(request.url.host)
        if request.headers.get("x-api-key") != self._api_key:
            return _api_error(401, "authentication_error", "invalid x-api-key")
        if request.method != "POST" or request.url.path != "/v1/messages":
            return _api_error(404, "not_found_error", f"{request.method} {request.url.path}")
        self.requests.append(json.loads(request.content))
        if not self._replies:
            return _api_error(400, "invalid_request_error", "no recorded reply left")
        stream = _stream(self._replies.popleft(), len(self.requests))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=stream)


def system_text(request: Mapping[str, Any]) -> str:
    """The system prompt of a Messages API request."""
    system = request.get("system", "")
    if isinstance(system, str):
        return system
    return "".join(str(block.get("text", "")) for block in system)


def user_texts(request: Mapping[str, Any]) -> list[str]:
    """The texts of a Messages API request's user messages, oldest first."""
    texts: list[str] = []
    for message in request["messages"]:
        if message["role"] != "user":
            continue
        content = message["content"]
        if isinstance(content, str):
            texts.append(content)
        else:
            texts.extend(str(block["text"]) for block in content if block.get("type") == "text")
    return texts


# --- The browser ------------------------------------------------------------------------------


class Caller:
    """The person on the line: silence, or the line being said, one frame at a time."""

    def __init__(self) -> None:
        self._speech = bytearray()
        self._said = asyncio.Event()
        self._line_started = True
        # When each line started to go into the microphone (time.monotonic()).
        self.started_at: list[float] = []

    async def say(self, line: CallerLine) -> None:
        """Say ``line``, returning once all of it has gone into the microphone."""
        self._speech = bytearray(line.audio)
        self._said = asyncio.Event()
        self._line_started = False
        await self._said.wait()

    def next_frame(self, size: int) -> bytes:
        if not self._speech:
            return bytes(size)
        if not self._line_started:
            self._line_started = True
            self.started_at.append(time.monotonic())
        frame = bytes(self._speech[:size])
        del self._speech[:size]
        if not self._speech:
            self._said.set()
        return frame.ljust(size, b"\0")


class CallerMicrophone(BaseInputTransport):
    """Sends the caller's audio in real time, 20 ms at a time, as the browser does."""

    def __init__(self, caller: Caller) -> None:
        super().__init__(TransportParams(audio_in_enabled=True))  # pyright: ignore[reportUnknownMemberType] (untyped **kwargs)
        self._caller = caller
        self._streaming: asyncio.Task[None] | None = None
        self.seconds_sent = 0.0

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)
        if self._streaming is None:
            self._streaming = asyncio.create_task(self._stream())

    async def stop(self, frame: EndFrame) -> None:
        await self._stop_streaming()
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame) -> None:
        await self._stop_streaming()
        await super().cancel(frame)

    async def _stop_streaming(self) -> None:
        if self._streaming is not None:
            self._streaming.cancel()
            await asyncio.gather(self._streaming, return_exceptions=True)
            self._streaming = None

    async def _stream(self) -> None:
        if self.sample_rate != CALLER_SAMPLE_RATE:
            raise ValueError(f"the caller lines are 16 kHz, the pipeline wants {self.sample_rate}")
        size = round(self.sample_rate * FRAME_SECONDS) * 2
        due = time.monotonic()
        while True:
            audio = self._caller.next_frame(size)
            await self.push_audio_frame(
                InputAudioRawFrame(audio=audio, sample_rate=self.sample_rate, num_channels=1)
            )
            self.seconds_sent += FRAME_SECONDS
            due += FRAME_SECONDS
            await asyncio.sleep(max(0.0, due - time.monotonic()))


class AgentVoice:
    """When the agent's voice starts and stops in the caller's speaker."""

    def __init__(self) -> None:
        self.started_at: list[float] = []
        self.stopped_at: list[float] = []
        self._changed = asyncio.Event()

    def started(self) -> None:
        self.started_at.append(time.monotonic())
        self._notify()

    def stopped(self) -> None:
        self.stopped_at.append(time.monotonic())
        self._notify()

    def _notify(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    async def wait_until(self, *, started: int = 0, stopped: int = 0, timeout: float = 30) -> None:
        """Wait until the voice has started ``started`` times and stopped ``stopped`` times."""
        async with asyncio.timeout(timeout):
            while len(self.started_at) < started or len(self.stopped_at) < stopped:
                await self._changed.wait()


class AgentSpeaker(BaseOutputTransport):
    """Plays the agent's audio in real time, as the browser's speaker does."""

    def __init__(self, on_ready: Callable[[], Awaitable[None]]) -> None:
        super().__init__(TransportParams(audio_out_enabled=True))  # pyright: ignore[reportUnknownMemberType] (untyped **kwargs)
        self._on_ready = on_ready
        self._playing_until = 0.0
        self.voice = AgentVoice()

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)
        await self._on_ready()

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        seconds = len(frame.audio) / (frame.sample_rate * frame.num_channels * 2)
        now = time.monotonic()
        self._playing_until = max(self._playing_until, now) + seconds
        await asyncio.sleep(self._playing_until - now)
        return True

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        # The transport announces the agent's voice both ways: count it once.
        if direction is FrameDirection.DOWNSTREAM:
            if isinstance(frame, BotStartedSpeakingFrame):
                self.voice.started()
            elif isinstance(frame, BotStoppedSpeakingFrame):
                self.voice.stopped()
        await super().push_frame(frame, direction)


class BrowserCall(BaseTransport):
    """The browser end of a call, as the agent's transport sees it."""

    def __init__(self, caller: Caller) -> None:
        super().__init__()
        self.microphone = CallerMicrophone(caller)
        self.speaker = AgentSpeaker(self._connected)
        for event in ("on_client_connected", "on_client_disconnected", "on_app_message"):
            self._register_event_handler(event)

    def input(self) -> CallerMicrophone:
        return self.microphone

    def output(self) -> AgentSpeaker:
        return self.speaker

    async def _connected(self) -> None:
        await self._call_event_handler("on_client_connected", "caller")  # pyright: ignore[reportUnknownMemberType]

    async def hang_up(self) -> None:
        await self._call_event_handler("on_client_disconnected", "caller")  # pyright: ignore[reportUnknownMemberType]


class Page:
    """The call page: collects the notices the agent sends it."""

    def __init__(self) -> None:
        self.messages: list[Any] = []

    def send_app_message(self, message: Any) -> None:
        self.messages.append(message)
