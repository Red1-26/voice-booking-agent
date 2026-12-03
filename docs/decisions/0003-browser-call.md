# ADR-0003 — Talk to the agent from a local browser page

- Status: Accepted
- Date: 2026-12-03

## Context
Phase 1 is a spoken conversation in French with the agent from a browser, with every stage of
each turn timed. It must not add a paid service beyond Deepgram and Anthropic, and the browser
and the agent run on the developer's own machine.

Three risks shape the design:
- The page starts paid requests. Another website open in the same browser must not be able to start
  a call.
- A caller who says « mm-hmm » while the agent talks must not cut it off. A real interruption must
  stop it at once.
- The latency figure in the README must be reproducible and must say what it measures.

## Decision
- **Transport.** The agent uses Pipecat's SmallWebRTC transport (aiortc), and a FastAPI app on
  `127.0.0.1:7860` serves it (`make dev`).
  - The peer connections have no ICE server: the browser and the agent connect over host
    candidates. No STUN request leaves the machine, and no TURN or relay service is needed.
  - The page gathers its candidates before it sends the offer (no trickle ICE).
  - One call runs at a time (SmallWebRTC's single-connection mode). A second offer gets a 409.
- **Protection of the page.**
  - The server listens on 127.0.0.1 and answers only to the hosts `127.0.0.1` and `localhost`, which
    defeats DNS rebinding.
  - It refuses any request other than GET whose `Origin` is not the page.
  - It serves no API documentation routes.
- **Pipeline.** Audio flows browser → Deepgram Flux speech-to-text → user turn aggregator → Claude
  Haiku 5.5 → Deepgram Flux text-to-speech → browser.
  - Speech-to-text uses `flux-general-multi` with `language_hint=fr`.
  - Claude streams its replies, capped at 400 tokens.
  - Text-to-speech uses the stock voice `flux-chloe-fr`.
  - Both Deepgram connections use the EU endpoint with `mip_opt_out=true`. A test checks both.
  - The system prompt is `prompts/system.fr.md`, filled in with the salon from `data/salon.toml`.
    Each call logs its version, the first 12 hex digits of the SHA-256 of the rendered text.
  - The conversation opens with a note that gives the salon's date and time.
  - The greeting comes from `data/salon.toml`. The salon loader refuses a greeting whose first
    sentence does not disclose the AI.
- **Turns and interruptions.** Flux decides when the caller has finished speaking (Pipecat's
  external turn strategies).
  - A new caller turn, and so an interruption, needs Flux's start of turn and words that are not
    backchannels.
  - While the agent speaks, it takes at least two such words. « mm-hmm », « oui », « d'accord » or
    « euh » leave the agent talking; « attendez, une question » stops it.
  - While the agent is silent, one word starts the turn, because « oui » is then an answer.
  - A backchannel that starts no turn is dropped from the transcript.
  - The caller is muted until the greeting has been spoken in full, so the AI disclosure is always
    heard.
- **Timing.** An observer timestamps five stages and writes one JSON line per turn to
  `logs/timings.jsonl` (git-ignored). Each line holds the call id, the stage times and nothing that
  anyone said.
  - **End of speech**: the Silero VAD's verdict minus its stop delay, which is when the voice
    actually stopped. The VAD only times the turn; Flux decides it.
  - **Final transcript**: the last final transcription before the reply.
  - **First token**: Claude's first text token.
  - **First audio**: the first synthesised audio from the text-to-speech.
  - **Audio played**: the moment the transport starts sending the reply's audio to the browser.

  Observers run behind a queue, so every stage uses the pipeline clock reading taken when its frame
  was pushed. Voice-to-voice latency runs from end of speech to audio played.

  The page also measures the same span from the listener's side. It runs from the last moment the
  microphone heard the caller to the first moment the agent's voice reached the speaker, which adds
  the network, the jitter buffer and the audio output that the server cannot see. The page sends
  each measurement over the data channel, and the server validates it before it goes into the
  same log.
- **Metering.** Costs follow ADR-0002 and are counted from what the pipeline sends.
  - Speech-to-text: the seconds of audio that reach it, recorded every 10 seconds and at the end of
    the call.
  - Text-to-speech: the characters sent to it, the greeting included. Pipecat's own count resets
    when the caller interrupts, which would hide text already sent.
  - Claude: the token counts in each response.
  - A budget that reaches 100 % during a call ends the call at once, without a spoken goodbye,
    which would itself be a paid request. The 80 % warning shows on the page and in the console;
    it is never spoken, because it concerns the developer's bill, not the caller.
- **Recording.** Only with `--record`: both sides of each call, as a stereo WAV file in
  `recordings/<call id>.wav` (git-ignored).

## Consequences
- Speech stays in the EU, on Deepgram's EU endpoint. The text of the conversation goes to
  Anthropic's API, which documents no EU inference option; no audio is sent to Anthropic.
- The demo works only on the machine that runs the agent. A remote browser would need a STUN or
  TURN server; the phone transport (Twilio) comes in a later phase.
- The server-side latency leaves out the browser's jitter buffer and audio output. The listener-side
  latency includes them but depends on the room: echo and background noise move its thresholds.
  The two are reported separately.
- Flux and the VAD can disagree on when speech ended by a few hundred milliseconds. Turns follow
  Flux; timings follow the VAD.
- The backchannel list is French and hand-made: real calls will tell where it needs tuning.
- Pipecat changes quickly. It is pinned to `~=1.17.0`, and its APIs were checked against the
  installed source.
