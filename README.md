# Voice Booking Agent

A French-speaking AI receptionist that books hair appointments by phone and in the browser, designed to
production standards: measured latency, reproducible evaluations, privacy by design.

> **Demo project.** *Le Peigne Lunaire* is a fictional salon. The agent always introduces itself as an AI,
> and no real customer data is used.

<!-- Phase 4: demo GIF -->

## Results

Filled in by `make eval` (Phase 3).

| Metric | Value |
| --- | --- |
| Voice-to-voice latency, p50 / p95 | coming in Phase 1 |
| Booking success rate | coming in Phase 3 |
| Cost per call | coming in Phase 3 |

## How it works

<!-- Phase 1: architecture diagram -->
Caller → Twilio or WebRTC → Deepgram Flux STT (EU) → Claude Haiku 5.5 with booking tools →
Deepgram Flux TTS (EU) → caller.

## Quickstart

```bash
make setup            # install dependencies and git hooks
cp .env.example .env  # then add your own keys
make check            # lint, typecheck, test
```

The Anthropic key goes in `VOICE_AGENT_ANTHROPIC_API_KEY`, never in `ANTHROPIC_API_KEY`: Claude Code
reads that variable, and must never be able to use the agent's key. The app refuses to start while
`ANTHROPIC_API_KEY` is set.

## Talk to the agent

```bash
make dev                  # then open http://127.0.0.1:7860 in Chrome or Firefox
make dev ARGS=--record    # also save each call's audio to recordings/: your own test calls only
make dev ARGS=--verbose   # debug logs
```

Click **Appeler** and allow the microphone. The agent greets you and says it is an AI; you can
speak once the greeting is over. Ask about opening hours, services, prices or stylists. A
« mm-hmm » or a « d'accord » while the agent talks leaves it talking; two real words cut it off.

- Everything runs on your machine: the page and the agent connect directly, without any STUN or
  relay server. One call at a time, five minutes at most.
- Headphones give the cleanest latency figures. With speakers, the browser's echo cancellation keeps
  the agent from hearing itself.
- The page shows each provider's spending once it passes 80 % of its budget.

Every answered turn adds a line to `logs/timings.jsonl` (git-ignored), with the five stages timed
from the end of the caller's speech. Times only, never what anyone said:

```json
{"event": "turn", "call_id": "20261203T180005Z-1a2b3c", "turn": 1,
 "timestamps": {"end_of_speech": "2026-12-03T18:00:12.480+00:00", "...": "..."},
 "since_end_of_speech_ms": {"final_transcript": 310, "first_token": 720, "first_audio": 940,
                            "audio_played": 960},
 "voice_to_voice_ms": 960}
```

The figures above are an example of the format, not a measurement. The page also measures
voice-to-voice latency from the listener's side, microphone to speaker, and logs it as
`listener_latency` events. How each figure is taken: [ADR-0003](docs/decisions/0003-browser-call.md).

## Costs

Each provider has a budget, 20 US dollars by default (`ANTHROPIC_BUDGET_USD`, `DEEPGRAM_BUDGET_USD`).
The app estimates every request's cost from the list prices in [data/prices.toml](data/prices.toml),
each recorded with its source and date. At 80 % of a budget it warns; at 100 % it refuses new calls.
The running totals live in `var/spend.json` (git-ignored): delete it to count from zero again.
Every call is capped at five minutes. Details in [ADR-0002](docs/decisions/0002-spending-guard.md).

## Compliance

- The agent says it is an AI in its first sentence (EU AI Act, Article 50).
- Inbound calls only; no audio recording by default; transcripts deleted after 7 days.
- Speech runs on Deepgram's EU endpoint, opted out of model improvement.
- Full privacy notice: coming in Phase 4.

## Limitations

- **Claude is not hosted in the EU.** Speech is processed on Deepgram's EU endpoint, but the text of
  the conversation goes to Anthropic's API, which documents no EU inference option. No audio is
  sent to Anthropic.
- **Browser only, on one machine.** The page must run on the computer that runs the agent. The phone
  line (Twilio) comes in a later phase.
- **No booking yet.** The agent answers questions about the salon and never confirms an
  appointment. Booking tools come in a later phase.
- **One call at a time.** A second caller is told that a call is in progress.
- **Listener-side latency depends on the room.** Echo and background noise shift its thresholds.
  The server-side figure does not depend on them.

## License

MIT
