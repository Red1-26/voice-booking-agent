"""One browser call: the Pipecat pipeline, and the rules that end it.

Audio flows from the browser to Deepgram Flux speech-to-text (EU endpoint, ``mip_opt_out``), then
to the user turn aggregator (Silero VAD for timing, Flux turns, backchannel filter, greeting
mute), to Claude Haiku 5.5 (streaming), to Deepgram Flux text-to-speech (EU endpoint,
``mip_opt_out``) and back to the browser.

A call ends when the caller hangs up, at the five-minute limit (after a spoken goodbye), or as
soon as a budget is used up or the spending ledger cannot be written.
"""

from __future__ import annotations

import asyncio
import logging
import math
import secrets
import time
import wave
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from anthropic import AsyncAnthropic
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    ConnectionMode,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner

from voice_agent.call_limit import enforce_call_limit
from voice_agent.metering import SpendMeter, SpendObserver
from voice_agent.notices import (
    CALL_ENDING_SOON,
    LEDGER_UNWRITABLE,
    TIME_LIMIT_REACHED,
    budget_notice,
)
from voice_agent.pipecat_typing import add_event_handler
from voice_agent.prompt import SystemPrompt, call_opening_note
from voice_agent.providers import (
    ANTHROPIC_API_URL,
    CLAUDE_MODEL,
    DEEPGRAM_STT_MODEL,
    DEEPGRAM_STT_URL,
    DEEPGRAM_TTS_URL,
    DEEPGRAM_TTS_VOICE,
)
from voice_agent.settings import Settings
from voice_agent.spend import BudgetState, LedgerError, ProviderSpend
from voice_agent.startup import CallSetup
from voice_agent.timing import JsonLinesLog, TimingObserver, TurnTimer, iso_time
from voice_agent.turns import (
    user_mute_strategies,
    user_turn_strategies,
    user_turn_strategies_params,
)

if TYPE_CHECKING:
    import httpx2

logger = logging.getLogger(__name__)

# Spoken 15 seconds before the five-minute limit.
GOODBYE: Final = (
    "Nous arrivons à la durée maximale de cet appel de démonstration, qui est de cinq minutes. "
    "Merci de votre appel, et à bientôt !"
)

# Replies are one to three short sentences; the cap bounds the cost of a runaway one.
MAX_REPLY_TOKENS: Final = 400

TTS_SAMPLE_RATE: Final = 24_000

# The browser's latency report is untrusted input: anything outside this range is dropped.
_MAX_LISTENER_LATENCY_MS: Final = 60_000


class Page(Protocol):
    """Where the call sends notices for the page: the WebRTC data channel."""

    def send_app_message(self, message: Any) -> None: ...


@dataclass(frozen=True)
class Services:
    stt: FrameProcessor
    llm: FrameProcessor
    tts: FrameProcessor


def create_services(
    settings: Settings,
    system_prompt: SystemPrompt,
    *,
    anthropic_http_client: httpx2.AsyncClient | None = None,
) -> Services:
    """The three paid services, each with its key passed explicitly.

    ``anthropic_http_client`` replaces the HTTP layer under the Anthropic client: the tests replay
    recorded responses through it. The address and the key are set here either way.
    """
    deepgram_key = settings.deepgram_api_key.get_secret_value()
    anthropic_key = settings.voice_agent_anthropic_api_key.get_secret_value()
    stt = DeepgramFluxSTTService(
        api_key=deepgram_key,
        url=DEEPGRAM_STT_URL,
        mip_opt_out=True,
        settings=DeepgramFluxSTTService.Settings(
            model=DEEPGRAM_STT_MODEL, language_hints=[Language.FR]
        ),
    )
    llm = AnthropicLLMService(
        api_key=anthropic_key,
        # Built here so that the key can only go to Anthropic's API (see ANTHROPIC_API_URL).
        client=AsyncAnthropic(
            api_key=anthropic_key, base_url=ANTHROPIC_API_URL, http_client=anthropic_http_client
        ),
        settings=AnthropicLLMService.Settings(
            model=CLAUDE_MODEL,
            system_instruction=system_prompt.text,
            max_tokens=MAX_REPLY_TOKENS,
        ),
    )
    tts = DeepgramFluxTTSService(
        api_key=deepgram_key,
        url=DEEPGRAM_TTS_URL,
        mip_opt_out=True,
        sample_rate=TTS_SAMPLE_RATE,
        settings=DeepgramFluxTTSService.Settings(voice=DEEPGRAM_TTS_VOICE),
    )
    return Services(stt=stt, llm=llm, tts=tts)


def new_call_id(now: datetime) -> str:
    """A unique, sortable call id. It says when the call happened, nothing about who called."""
    return f"{now.astimezone(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


def listener_latency(message: object) -> int | None:
    """The browser's voice-to-voice measurement, if ``message`` is a well-formed report."""
    if not isinstance(message, dict):
        return None
    fields = cast(Mapping[str, object], message)
    if fields.get("type") != "listener-latency":
        return None
    value = fields.get("voice_to_voice_ms")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if not math.isfinite(value) or not 0 <= value <= _MAX_LISTENER_LATENCY_MS:
        return None
    return round(value)


class Call:
    """One call, from the greeting to the hang-up."""

    def __init__(
        self,
        setup: CallSetup,
        transport: BaseTransport,
        services: Services,
        page: Page,
        *,
        now: datetime | None = None,
    ) -> None:
        start = now or datetime.now(UTC)
        self.id = new_call_id(start)
        self._setup = setup
        self._page = page
        self._timings = JsonLinesLog(setup.timings_path)
        self._hang_up = asyncio.Event()
        self._end_reason = "pipeline_ended"
        self._connected_at: float | None = None
        self._limit_task: asyncio.Task[None] | None = None

        self.context = context = LLMContext(
            messages=[{"role": "developer", "content": call_opening_note(setup.salon, start)}]
        )
        aggregators = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                # Turns come from Flux; the VAD times the end of speech.
                vad_analyzer=SileroVADAnalyzer(),
                user_turn_strategies=user_turn_strategies(),
                user_turn_strategies_params=user_turn_strategies_params(),
                user_mute_strategies=user_mute_strategies(),
            ),
        )
        processors: list[FrameProcessor] = [
            transport.input(),
            services.stt,
            aggregators.user(),
            services.llm,
            services.tts,
            transport.output(),
        ]
        if setup.recordings_dir is not None:
            recorder = AudioBufferProcessor(num_channels=2, auto_start_recording=True)
            add_event_handler(recorder, "on_audio_data", self._save_recording)
            processors.append(recorder)
        processors.append(aggregators.assistant())

        self.pipeline = Pipeline(processors)
        clock = SystemClock()
        self._meter = SpendMeter(
            setup.guard,
            setup.prices,
            on_budget_change=self._budget_changed,
            on_ledger_failure=self._ledger_failed,
        )
        self.worker = PipelineWorker(
            self.pipeline,
            params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
            observers=[
                TimingObserver(TurnTimer(self._timings, self.id), clock),
                SpendObserver(self._meter, stt=services.stt, tts=services.tts),
            ],
            clock=clock,
            enable_rtvi=False,
            # A service that cannot work (a rejected key, say) ends the call.
            processor_unusable_policy=ProcessorUnusablePolicy.END,
        )
        add_event_handler(transport, "on_client_connected", self._client_connected)
        add_event_handler(transport, "on_client_disconnected", self._client_disconnected)
        add_event_handler(transport, "on_app_message", self._app_message)

    async def run(self) -> None:
        """Run the call until it ends, then record what remains of its spending."""
        self._timings.write(
            {
                "event": "call_started",
                "call_id": self.id,
                "at": iso_time(time.time()),
                "prompt_version": self._setup.system_prompt.version,
                "llm_model": CLAUDE_MODEL,
                "stt_model": DEEPGRAM_STT_MODEL,
                "tts_voice": DEEPGRAM_TTS_VOICE,
                "recording": self._setup.recording,
            }
        )
        logger.info("Call %s started.", self.id)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(self.worker)
        watcher = asyncio.create_task(self._cancel_on_hang_up())
        try:
            await runner.run()
        finally:
            watcher.cancel()
            if self._limit_task is not None:
                self._limit_task.cancel()
            await self._meter.record_pending()
            duration = (
                None
                if self._connected_at is None
                else round(time.monotonic() - self._connected_at, 1)
            )
            self._timings.write(
                {
                    "event": "call_ended",
                    "call_id": self.id,
                    "at": iso_time(time.time()),
                    "reason": self._end_reason,
                    "duration_s": duration,
                }
            )
            logger.info("Call %s ended (%s).", self.id, self._end_reason)

    def hang_up(self, reason: str, notice: str | None = None) -> None:
        """Ask the call to end. The first reason given is the one logged."""
        if self._hang_up.is_set():
            return
        self._end_reason = reason
        if notice is not None:
            self._notify({"type": "call-ended", "reason": reason, "message": notice})
        self._hang_up.set()

    async def _cancel_on_hang_up(self) -> None:
        await self._hang_up.wait()
        await self.worker.cancel(reason=self._end_reason)

    def _notify(self, message: dict[str, object]) -> None:
        try:
            self._page.send_app_message(message)
        except Exception:  # A notice must never break the call.
            logger.warning("Could not send a notice to the page.", exc_info=True)

    async def _client_connected(self, transport: BaseTransport, client: object) -> None:
        self._connected_at = time.monotonic()
        # The greeting comes first and cannot be interrupted: it discloses the AI.
        await self.worker.queue_frames([TTSSpeakFrame(self._setup.salon.greeting)])
        self._limit_task = asyncio.create_task(
            enforce_call_limit(self._setup.limit, self._say_goodbye, self._time_is_up)
        )

    async def _client_disconnected(self, transport: BaseTransport, client: object) -> None:
        self.hang_up("caller_hung_up")

    async def _app_message(self, transport: BaseTransport, message: object, sender: object) -> None:
        latency = listener_latency(message)
        if latency is not None:
            self._timings.write(
                {
                    "event": "listener_latency",
                    "call_id": self.id,
                    "at": iso_time(time.time()),
                    "voice_to_voice_ms": latency,
                }
            )

    async def _say_goodbye(self) -> None:
        self._notify({"type": "call-ending", "message": CALL_ENDING_SOON})
        await self.worker.queue_frames([TTSSpeakFrame(GOODBYE)])

    async def _time_is_up(self) -> None:
        self.hang_up("time_limit", TIME_LIMIT_REACHED)

    async def _budget_changed(self, spend: ProviderSpend) -> None:
        notice = budget_notice(spend)
        self._notify({"type": "budget", "state": spend.state.value, "message": notice})
        if spend.state is BudgetState.EXHAUSTED:
            # No new request may go out: the call ends now, without a spoken goodbye.
            self.hang_up("budget_used_up", notice)

    async def _ledger_failed(self, error: LedgerError) -> None:
        self.hang_up("ledger_unwritable", LEDGER_UNWRITABLE)

    async def _save_recording(
        self,
        processor: AudioBufferProcessor,
        audio: bytes,
        sample_rate: int,
        num_channels: int,
    ) -> None:
        recordings_dir = self._setup.recordings_dir
        if recordings_dir is None or not audio:
            return
        recordings_dir.mkdir(parents=True, exist_ok=True)
        path = recordings_dir / f"{self.id}.wav"
        with wave.open(str(path), "wb") as file:
            file.setnchannels(num_channels)
            file.setsampwidth(2)
            file.setframerate(sample_rate)
            file.writeframes(audio)
        logger.info("Recording saved to %s.", path)


async def run_call(connection: SmallWebRTCConnection, setup: CallSetup) -> None:
    """Run one browser call over an established WebRTC connection."""
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    )
    services = create_services(setup.settings, setup.system_prompt)
    call = Call(setup, transport, services, page=connection)
    try:
        await call.run()
    finally:
        await connection.disconnect()


class CallManager:
    """Answers WebRTC offers and runs at most one call at a time."""

    def __init__(self, setup: CallSetup) -> None:
        self._setup = setup
        # No ICE server: the browser and the agent run on the same machine, so no STUN request
        # (and no IP address) leaves it.
        self._handler = SmallWebRTCRequestHandler(connection_mode=ConnectionMode.SINGLE)
        self._task: asyncio.Task[None] | None = None

    @property
    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    async def answer(self, sdp: str, sdp_type: str) -> dict[str, str]:
        async def start(connection: SmallWebRTCConnection) -> None:
            self._task = asyncio.create_task(run_call(connection, self._setup))

        answer = await self._handler.handle_web_request(
            SmallWebRTCRequest(sdp=sdp, type=sdp_type), start
        )
        if answer is None:
            raise RuntimeError("the WebRTC offer produced no answer")
        return answer

    async def close(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        await self._handler.close()
