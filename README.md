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

## Compliance

- The agent says it is an AI in its first sentence (EU AI Act, Article 50).
- Inbound calls only; no audio recording by default; transcripts deleted after 7 days.
- Speech runs on Deepgram's EU endpoint, opted out of model improvement.
- Full privacy notice: coming in Phase 4.

## Limitations

Documented as they are found.

## License

MIT
