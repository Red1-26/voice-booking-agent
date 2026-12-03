"""Tests for the call: paid services pinned to their endpoints, and the call's own rules.

The services are built but never started, so nothing here touches the network.
"""

from __future__ import annotations

import asyncio
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from anthropic import AsyncAnthropic
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.transports.base_transport import BaseTransport

from voice_agent.call import (
    GOODBYE,
    MAX_REPLY_TOKENS,
    Call,
    Services,
    create_services,
    listener_latency,
    new_call_id,
)
from voice_agent.prompt import load_system_prompt
from voice_agent.salon import load_salon
from voice_agent.settings import Settings, load_settings
from voice_agent.spend import SpendLedger
from voice_agent.startup import CallSetup, load_call_setup

ANTHROPIC_KEY = "fake-anthropic-key-for-tests"
DEEPGRAM_KEY = "fake-deepgram-key-for-tests"


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("VOICE_AGENT_ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    monkeypatch.setenv("DEEPGRAM_API_KEY", DEEPGRAM_KEY)
    return load_settings(None)


@pytest.fixture
def services(settings: Settings) -> Services:
    return create_services(settings, load_system_prompt(load_salon()))


def test_speech_to_text_uses_the_eu_endpoint_with_opt_out(services: Services) -> None:
    stt = services.stt
    assert isinstance(stt, DeepgramFluxSTTService)
    assert stt._url == "wss://api.eu.deepgram.com/v2/listen"  # pyright: ignore[reportPrivateUsage]
    query = stt._build_query_string().split("&")  # pyright: ignore[reportPrivateUsage]
    assert "mip_opt_out=true" in query
    assert "model=flux-general-multi" in query
    assert "language_hint=fr" in query


def test_text_to_speech_uses_the_eu_endpoint_with_opt_out(services: Services) -> None:
    tts = services.tts
    assert isinstance(tts, DeepgramFluxTTSService)
    assert tts._url == "wss://api.eu.deepgram.com/v2/speak"  # pyright: ignore[reportPrivateUsage]
    query = tts._build_query_string().split("&")  # pyright: ignore[reportPrivateUsage]
    assert "mip_opt_out=true" in query
    # A stock French voice from Deepgram's catalogue.
    assert "model=flux-chloe-fr" in query


def test_claude_gets_its_own_key_and_only_anthropic_s_address(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even with a base URL in the environment, the key goes to Anthropic and nowhere else.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://example.invalid")
    llm = create_services(settings, load_system_prompt(load_salon())).llm
    assert isinstance(llm, AnthropicLLMService)
    client = cast(AsyncAnthropic, llm._client)  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
    assert str(client.base_url).rstrip("/") == "https://api.anthropic.com"
    assert client.api_key == ANTHROPIC_KEY
    assert llm._settings.model == "claude-haiku-5-5"  # pyright: ignore[reportPrivateUsage]
    assert llm._settings.max_tokens == MAX_REPLY_TOKENS  # pyright: ignore[reportPrivateUsage]


def test_call_ids_are_sortable_and_say_nothing_about_the_caller() -> None:
    call_id = new_call_id(datetime(2026, 12, 3, 18, 0, 5, tzinfo=UTC))
    assert re.fullmatch(r"20261203T180005Z-[0-9a-f]{6}", call_id)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"type": "listener-latency", "voice_to_voice_ms": 812.4}, 812),
        ({"type": "listener-latency", "voice_to_voice_ms": 0}, 0),
        ({"type": "listener-latency", "voice_to_voice_ms": -1}, None),
        ({"type": "listener-latency", "voice_to_voice_ms": 60_001}, None),
        ({"type": "listener-latency", "voice_to_voice_ms": math.nan}, None),
        ({"type": "listener-latency", "voice_to_voice_ms": "812"}, None),
        ({"type": "listener-latency", "voice_to_voice_ms": True}, None),
        ({"type": "something-else", "voice_to_voice_ms": 812}, None),
        ("listener-latency", None),
        (None, None),
    ],
)
def test_the_page_latency_report_is_validated(message: object, expected: int | None) -> None:
    assert listener_latency(message) == expected


class FakeTransport(BaseTransport):
    def __init__(self) -> None:
        super().__init__()
        self._input = FrameProcessor(name="browser-in")
        self._output = FrameProcessor(name="browser-out")
        for event in ("on_client_connected", "on_client_disconnected", "on_app_message"):
            self._register_event_handler(event)

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._output


class FakePage:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    def send_app_message(self, message: Any) -> None:
        self.messages.append(message)


def setup_for(tmp_path: Path, settings: Settings, *, record: bool) -> CallSetup:
    setup = load_call_setup(
        record=record,
        env_file=None,
        ledger=SpendLedger(tmp_path / "var" / "spend.json"),
        timings_path=tmp_path / "logs" / "timings.jsonl",
        recordings_dir=tmp_path / "recordings",
    )
    assert setup.settings == settings
    return setup


def processor_types(call: Call) -> list[type]:
    return [type(processor) for processor in call.pipeline.processors]


def test_nothing_is_recorded_without_the_record_flag(
    tmp_path: Path, settings: Settings, services: Services
) -> None:
    setup = setup_for(tmp_path, settings, record=False)
    call = Call(setup, FakeTransport(), services, FakePage())
    assert AudioBufferProcessor not in processor_types(call)


def test_the_record_flag_adds_a_recorder(
    tmp_path: Path, settings: Settings, services: Services
) -> None:
    setup = setup_for(tmp_path, settings, record=True)
    call = Call(setup, FakeTransport(), services, FakePage())
    assert AudioBufferProcessor in processor_types(call)


def test_the_pipeline_runs_in_order(tmp_path: Path, settings: Settings, services: Services) -> None:
    setup = setup_for(tmp_path, settings, record=False)
    transport = FakeTransport()
    call = Call(setup, transport, services, FakePage())
    processors = call.pipeline.processors
    stages = [transport.input(), services.stt, services.llm, services.tts, transport.output()]
    positions = [processors.index(stage) for stage in stages]
    assert positions == sorted(positions)


def test_the_conversation_opens_with_the_date_and_time(
    tmp_path: Path, settings: Settings, services: Services
) -> None:
    setup = setup_for(tmp_path, settings, record=False)
    call = Call(
        setup,
        FakeTransport(),
        services,
        FakePage(),
        now=datetime(2026, 12, 3, 18, 5, tzinfo=UTC),
    )
    [note] = call.context.get_messages()
    assert note == {
        "role": "developer",
        "content": "Contexte (cette note ne vient pas de la personne qui appelle) : "
        "nous sommes le jeudi 3 décembre 2026 et il est 19 h 05, heure du salon.",
    }


def test_hanging_up_tells_the_page_why_once(
    tmp_path: Path, settings: Settings, services: Services
) -> None:
    page = FakePage()
    call = Call(setup_for(tmp_path, settings, record=False), FakeTransport(), services, page)
    call.hang_up("time_limit", "Appel terminé.")
    call.hang_up("caller_hung_up")
    assert page.messages == [
        {"type": "call-ended", "reason": "time_limit", "message": "Appel terminé."}
    ]


def test_the_listener_latency_lands_in_the_timings_log(
    tmp_path: Path, settings: Settings, services: Services
) -> None:
    setup = setup_for(tmp_path, settings, record=False)
    transport = FakeTransport()
    call = Call(setup, transport, services, FakePage())

    async def report() -> None:
        await transport._call_event_handler(  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
            "on_app_message", {"type": "listener-latency", "voice_to_voice_ms": 640}, "caller"
        )

    asyncio.run(report())
    text = setup.timings_path.read_text(encoding="utf-8")
    assert f'"call_id":"{call.id}"' in text
    assert '"voice_to_voice_ms":640' in text


def test_the_goodbye_is_french_and_names_the_limit() -> None:
    assert "cinq minutes" in GOODBYE
