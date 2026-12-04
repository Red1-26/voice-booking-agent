"""End-to-end calls: the whole pipeline in real time, with synthetic audio and simulated services.

Everything between the microphone and the speaker runs as in production: Silero VAD, the turn
strategies (backchannel filter, greeting mute), the spending guard, the timing log and the
recorder. Only the edges are simulated (see e2e_fakes.py): the browser, Deepgram Flux and Claude.
Nothing here touches the network or needs a secret. Each call takes a few seconds of real time:
``pytest -m "not e2e"`` skips them.
"""

from __future__ import annotations

import asyncio
import json
import wave
from array import array
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import pytest
from pipecat.services import websocket_service

from e2e_fakes import (
    AgentVoice,
    BrowserCall,
    Caller,
    FakeClaude,
    FakeDeepgram,
    Page,
    caller_lines,
    recorded_replies,
    system_text,
    user_texts,
)
from voice_agent.call import GOODBYE, MAX_REPLY_TOKENS, Call, create_services
from voice_agent.call_limit import CallLimit
from voice_agent.notices import CALL_ENDING_SOON, TIME_LIMIT_REACHED
from voice_agent.pricing import llm_cost, load_prices, stt_cost, tts_cost
from voice_agent.providers import (
    CLAUDE_MODEL,
    DEEPGRAM_EU_HOST,
    DEEPGRAM_STT_MODEL,
    DEEPGRAM_TTS_PRICING,
)
from voice_agent.spend import BudgetExhaustedError, Provider, SpendLedger
from voice_agent.startup import CallSetup, load_call_setup
from voice_agent.timing import STAGES

pytestmark = pytest.mark.e2e

ANTHROPIC_KEY: Final = "fake-anthropic-key-for-tests"
DEEPGRAM_KEY: Final = "fake-deepgram-key-for-tests"

LINES: Final = caller_lines()
REPLIES: Final = recorded_replies()

# How long the fake voice takes per character. The full conversation talks slowly enough for the
# caller to speak over the greeting and to interrupt the long reply; the other calls talk fast.
SLOW_MS_PER_CHARACTER: Final = 30.0
FAST_MS_PER_CHARACTER: Final = 15.0

CALL_TIMEOUT_SECONDS: Final = 90.0

Script = Callable[[Caller, BrowserCall], Coroutine[Any, Any, None]]


@dataclass(frozen=True)
class FinishedCall:
    """Everything a call left behind."""

    setup: CallSetup
    call_id: str
    page: Page
    deepgram: FakeDeepgram
    claude: FakeClaude
    caller: Caller
    voice: AgentVoice
    microphone_seconds: float

    def events(self, name: str) -> list[dict[str, Any]]:
        """The records of one kind in the timings log, in order."""
        lines = self.setup.timings_path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        return [record for record in records if record["event"] == name]


def run_call(
    folder: Path,
    script: Script,
    *,
    transcripts: Sequence[str] = (),
    ms_per_character: float = FAST_MS_PER_CHARACTER,
    record: bool = False,
    anthropic_budget_usd: str = "20",
    limit: CallLimit | None = None,
) -> FinishedCall:
    """Run one call from the greeting to its end, the caller following ``script``.

    ``transcripts`` are what Flux hears, one per stretch of speech the caller produces.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("ANTHROPIC_API_KEY", raising=False)
        patch.setenv("VOICE_AGENT_ANTHROPIC_API_KEY", ANTHROPIC_KEY)
        patch.setenv("DEEPGRAM_API_KEY", DEEPGRAM_KEY)
        patch.setenv("ANTHROPIC_BUDGET_USD", anthropic_budget_usd)
        patch.setenv("DEEPGRAM_BUDGET_USD", "20")
        setup = load_call_setup(
            record=record,
            env_file=None,
            ledger=SpendLedger(folder / "var" / "spend.json"),
            timings_path=folder / "logs" / "timings.jsonl",
            recordings_dir=folder / "recordings",
        )
        if limit is not None:
            setup = replace(setup, limit=limit)
        deepgram = FakeDeepgram(transcripts=transcripts, ms_per_character=ms_per_character)
        patch.setattr(websocket_service, "websocket_connect", deepgram.connect)
        return asyncio.run(_run(setup, deepgram, script))


async def _run(setup: CallSetup, deepgram: FakeDeepgram, script: Script) -> FinishedCall:
    claude = FakeClaude(REPLIES, api_key=ANTHROPIC_KEY)
    caller = Caller()
    browser = BrowserCall(caller)
    page = Page()
    services = create_services(
        setup.settings, setup.system_prompt, anthropic_http_client=claude.http_client
    )
    call = Call(setup, browser, services, page)
    call_task = asyncio.create_task(call.run())
    script_task = asyncio.create_task(script(caller, browser))
    try:
        async with asyncio.timeout(CALL_TIMEOUT_SECONDS):
            await asyncio.wait({call_task, script_task}, return_when=asyncio.FIRST_COMPLETED)
            if script_task.done() and script_task.exception() is not None:
                call.hang_up("test_failed")
            await call_task
    finally:
        script_task.cancel()
        results = await asyncio.gather(call_task, script_task, return_exceptions=True)
        await claude.http_client.aclose()
    for result in results:
        # The script is cancelled when the call ends without it (a budget, the time limit).
        if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
            raise result
    return FinishedCall(
        setup=setup,
        call_id=call.id,
        page=page,
        deepgram=deepgram,
        claude=claude,
        caller=caller,
        voice=browser.speaker.voice,
        microphone_seconds=browser.microphone.seconds_sent,
    )


def words(text: str) -> str:
    """``text`` with its spacing normalised."""
    return " ".join(text.split())


def seconds_of_speech(text: str, ms_per_character: float) -> float:
    return len(text) * ms_per_character / 1000


# --- A whole conversation ---------------------------------------------------------------------


async def converse(caller: Caller, browser: BrowserCall) -> None:
    """Talk over the greeting, ask two questions, acknowledge, interrupt, ask, hang up."""
    voice = browser.speaker.voice
    await voice.wait_until(started=1)  # the greeting
    await asyncio.sleep(0.3)
    await caller.say(LINES["q1"])  # over the greeting, which cannot be interrupted
    await voice.wait_until(stopped=1)
    await asyncio.sleep(0.4)
    await caller.say(LINES["q1"])  # asked again, now that the agent listens
    await voice.wait_until(stopped=2)
    await asyncio.sleep(0.4)
    await caller.say(LINES["q2"])
    await voice.wait_until(started=3)  # the long reply about services and prices
    await asyncio.sleep(1.0)
    await caller.say(LINES["bc"])  # "Oui, d'accord." while the agent talks
    await asyncio.sleep(1.5)  # Flux closes that turn after 1.1 s of silence
    await caller.say(LINES["int"])  # "Attendez, une autre question : ..."
    await voice.wait_until(stopped=4)  # the cut-off reply, then the answer to "int"
    await asyncio.sleep(0.3)
    await browser.hang_up()


@pytest.fixture(scope="module")
def conversation(tmp_path_factory: pytest.TempPathFactory) -> FinishedCall:
    return run_call(
        tmp_path_factory.mktemp("conversation"),
        converse,
        transcripts=[LINES[name].text for name in ("q1", "q1", "q2", "bc", "int")],
        ms_per_character=SLOW_MS_PER_CHARACTER,
    )


def test_the_greeting_discloses_the_ai_and_cannot_be_talked_over(
    conversation: FinishedCall,
) -> None:
    greeting = conversation.setup.salon.greeting
    assert "intelligence artificielle" in greeting.split(".")[0]
    assert words(conversation.deepgram.speech.spoken[0]) == words(greeting)
    voice, caller = conversation.voice, conversation.caller
    # The caller spoke while the greeting played...
    assert voice.started_at[0] < caller.started_at[0] < voice.stopped_at[0]
    # ...yet it was heard in full, and that question reached Claude only when asked again.
    heard = voice.stopped_at[0] - voice.started_at[0]
    assert heard > seconds_of_speech(greeting, SLOW_MS_PER_CHARACTER) - 0.2
    assert user_texts(conversation.claude.requests[0]).count(LINES["q1"].text) == 1


def test_each_question_reaches_claude_once_and_each_reply_is_spoken(
    conversation: FinishedCall,
) -> None:
    requests = conversation.claude.requests
    asked = [user_texts(request)[-1] for request in requests]
    assert asked == [LINES["q1"].text, LINES["q2"].text, LINES["int"].text]
    for request in requests:
        assert request["model"] == CLAUDE_MODEL
        assert request["max_tokens"] == MAX_REPLY_TOKENS
        assert request["stream"] is True
        assert system_text(request) == conversation.setup.system_prompt.text
    assert conversation.claude.hosts == {"api.anthropic.com"}
    spoken = [words(text) for text in conversation.deepgram.speech.spoken[1:]]
    assert spoken == [words(reply.text) for reply in REPLIES]


def test_a_backchannel_neither_interrupts_the_agent_nor_reaches_claude(
    conversation: FinishedCall,
) -> None:
    voice, caller = conversation.voice, conversation.caller
    backchannel_at, interruption_at = caller.started_at[3], caller.started_at[4]
    # "Oui, d'accord." came during the long reply, which kept playing until the interruption.
    assert voice.started_at[2] < backchannel_at
    assert voice.stopped_at[2] > interruption_at
    for request in conversation.claude.requests:
        assert LINES["bc"].text not in json.dumps(request, ensure_ascii=False)


def test_two_meaningful_words_cut_the_agent_off(conversation: FinishedCall) -> None:
    voice, caller = conversation.voice, conversation.caller
    interruption_at = caller.started_at[4]
    # "Attendez, une" stops the agent, within 2 s of the caller's first word (about 1 s here:
    # two words, then Flux and the pipeline)...
    assert 0 < voice.stopped_at[2] - interruption_at < 2
    # ...well before the end of a reply that had seconds left to run.
    heard = voice.stopped_at[2] - voice.started_at[2]
    assert heard < seconds_of_speech(REPLIES[1].text, SLOW_MS_PER_CHARACTER) - 2


def test_every_answer_is_timed_at_the_five_stages(conversation: FinishedCall) -> None:
    turns = conversation.events("turn")
    # Three answers: the greeting answers nothing, and the cut-off reply was heard in part.
    assert [turn["turn"] for turn in turns] == [1, 2, 3]
    for turn in turns:
        assert tuple(turn["timestamps"]) == STAGES
        moments = [datetime.fromisoformat(turn["timestamps"][stage]) for stage in STAGES]
        assert moments == sorted(moments)
        assert turn["voice_to_voice_ms"] == turn["since_end_of_speech_ms"]["audio_played"] > 0
    # The log holds stage names and times, never what anyone said.
    log = conversation.setup.timings_path.read_text(encoding="utf-8")
    for word in ("horaires", "samedi", "prestations", "accord", "dimanche", "balayage"):
        assert word not in log


def test_the_call_is_metered_but_not_recorded(conversation: FinishedCall) -> None:
    setup = conversation.setup
    prices = setup.prices
    claude = sum((llm_cost(reply.usage, prices.llm(CLAUDE_MODEL)) for reply in REPLIES), Decimal(0))
    assert setup.guard.spend(Provider.ANTHROPIC).spent_usd == claude
    characters = len(setup.salon.greeting) + sum(len(reply.text) for reply in REPLIES)
    speaking = tts_cost(characters, prices.tts(DEEPGRAM_TTS_PRICING))
    listening = stt_cost(
        Decimal(str(round(conversation.microphone_seconds, 2))), prices.stt(DEEPGRAM_STT_MODEL)
    )
    assert speaking < setup.guard.spend(Provider.DEEPGRAM).spent_usd <= speaking + listening
    [started] = conversation.events("call_started")
    assert started["recording"] is False
    assert not (setup.timings_path.parent.parent / "recordings").exists()
    [ended] = conversation.events("call_ended")
    assert ended["reason"] == "caller_hung_up"
    assert conversation.page.messages == []


def test_deepgram_is_reached_only_on_its_eu_endpoint_with_opt_out(
    conversation: FinishedCall,
) -> None:
    deepgram = conversation.deepgram
    assert deepgram.refused == []
    assert {connection.path for connection in deepgram.connections} == {"/v2/listen", "/v2/speak"}
    for connection in deepgram.connections:
        assert connection.host == DEEPGRAM_EU_HOST
        assert connection.query["mip_opt_out"] == ["true"]
        assert connection.headers == {"Authorization": f"Token {DEEPGRAM_KEY}"}
    # Flux heard each line the caller said, and nothing else.
    assert deepgram.turns.remaining == []
    assert deepgram.turns.unexpected == 0


# --- Shorter calls ----------------------------------------------------------------------------


async def ask_once_and_hang_up(caller: Caller, browser: BrowserCall) -> None:
    voice = browser.speaker.voice
    await voice.wait_until(stopped=1)
    await asyncio.sleep(0.3)
    await caller.say(LINES["q1"])
    await voice.wait_until(stopped=2)
    await asyncio.sleep(0.3)
    await browser.hang_up()


async def ask_two_questions(caller: Caller, browser: BrowserCall) -> None:
    voice = browser.speaker.voice
    await voice.wait_until(stopped=1)
    await asyncio.sleep(0.3)
    await caller.say(LINES["q1"])
    await voice.wait_until(stopped=2)
    await asyncio.sleep(0.3)
    await caller.say(LINES["q2"])
    await asyncio.sleep(CALL_TIMEOUT_SECONDS)  # the call ends without the caller


async def stay_on_the_line(caller: Caller, browser: BrowserCall) -> None:
    await asyncio.sleep(CALL_TIMEOUT_SECONDS)  # the call ends without the caller


def peak(samples: Sequence[int]) -> int:
    return max((abs(sample) for sample in samples), default=0)


def test_the_record_flag_saves_the_call_as_a_stereo_wav(tmp_path: Path) -> None:
    finished = run_call(tmp_path, ask_once_and_hang_up, transcripts=[LINES["q1"].text], record=True)
    [recording] = (tmp_path / "recordings").iterdir()
    assert recording.name == f"{finished.call_id}.wav"
    with wave.open(str(recording)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth()) == (2, 2)
        rate = wav.getframerate()
        samples = array("h", wav.readframes(wav.getnframes()))
    # The caller on one channel and the agent on the other, for the whole call.
    assert len(samples) / 2 / rate > LINES["q1"].seconds
    assert peak(samples[0::2]) > 2_000
    assert peak(samples[1::2]) > 2_000
    [started] = finished.events("call_started")
    assert started["recording"] is True


def test_a_budget_used_up_mid_call_ends_it_and_refuses_new_calls(tmp_path: Path) -> None:
    first_reply = llm_cost(REPLIES[0].usage, load_prices().llm(CLAUDE_MODEL))
    # The first reply takes 90 % of the budget (a warning), the second takes the rest.
    budget = first_reply / Decimal("0.9")
    finished = run_call(
        tmp_path,
        ask_two_questions,
        transcripts=[LINES["q1"].text, LINES["q2"].text],
        anthropic_budget_usd=str(budget),
    )
    notices = [
        (message["type"], message.get("state") or message.get("reason"))
        for message in finished.page.messages
    ]
    assert notices == [
        ("budget", "warning"),
        ("budget", "exhausted"),
        ("call-ended", "budget_used_up"),
    ]
    assert len(finished.claude.requests) == 2
    [ended] = finished.events("call_ended")
    assert ended["reason"] == "budget_used_up"
    with pytest.raises(BudgetExhaustedError):
        finished.setup.guard.ensure_call_allowed()


def test_the_time_limit_says_goodbye_then_hangs_up(tmp_path: Path) -> None:
    limit = CallLimit(max_seconds=5.0, goodbye_lead_seconds=2.5)
    finished = run_call(tmp_path, stay_on_the_line, limit=limit)
    greeting = finished.setup.salon.greeting
    spoken = [words(text) for text in finished.deepgram.speech.spoken]
    assert spoken == [words(greeting), words(GOODBYE)]
    assert finished.page.messages == [
        {"type": "call-ending", "message": CALL_ENDING_SOON},
        {"type": "call-ended", "reason": "time_limit", "message": TIME_LIMIT_REACHED},
    ]
    [ended] = finished.events("call_ended")
    assert ended["reason"] == "time_limit"
    assert limit.max_seconds <= ended["duration_s"] < limit.max_seconds + 1.5
    assert finished.claude.requests == []
