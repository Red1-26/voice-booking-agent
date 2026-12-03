# ADR-0001 — Use Pipecat for the real-time voice pipeline

- Status: Proposed
- Date: 2026-12-02

## Context
The agent needs a full-duplex, low-latency pipeline: audio transport (browser WebRTC first, phone through
Twilio later), streaming speech-to-text, a streaming LLM with tool calls, streaming text-to-speech,
interruption handling and end-of-turn detection. The portfolio value lies in measurement, evaluation and
compliance, not in re-implementing audio plumbing.

## Options
1. **Pipecat**: open-source Python framework with WebRTC and Twilio transports and Deepgram and
   Anthropic integrations.
2. **LiveKit Agents**: comparable framework, built around LiveKit's media server.
3. **Custom asyncio pipeline**: full control, but weeks of audio edge cases before any measurable result.
4. **Deepgram Voice Agent API**: all-in-one, but it hides the per-stage timings this project measures.

## Decision
Use Pipecat for transports and pipeline plumbing. Build in this repository: per-stage latency
instrumentation, listener-side latency measurement, the booking tools and the evaluation harness.

## Consequences
- Faster path to a working demo; effort goes to the parts that differentiate the project.
- We depend on Pipecat's abstractions and release cadence: pin versions and keep integration code thin.
- Framework-reported latency is not trusted on its own; we also measure from the listener's side.
