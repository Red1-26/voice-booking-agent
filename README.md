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

Documented as they are found.

## License

MIT
