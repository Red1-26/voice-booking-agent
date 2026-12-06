# voice-booking-agent

A French-speaking voice agent for Le Peigne Lunaire, a fictional hair salon: you talk to it from your browser, and it answers your questions about the salon.

## What it does

- Talks with you in real time: Deepgram Flux hears you and speaks, and Claude Haiku 5.5 answers.
- Knows the salon's services, prices, stylists, opening hours and policies from a single data file, and says when it does not know.
- Stops talking as soon as you speak, but not for a simple « mm-hmm ».
- Times every stage of each answer, and caps spending at $20 per provider by default, and each call at 5 minutes.

## Latency

Median voice to voice, from the end of your speech to the start of the answer: 1.4 s measured by the agent, 1.9 s as heard in the browser. These figures come from the 2 turns of a single test call on 2026-12-03, made with an earlier, shorter system prompt; `make latency` measures your own calls.

## Run it

You need Python 3.12 or later, uv, GNU Make, a browser with a microphone, and API keys from Deepgram and Anthropic.

1. Copy `.env.example` to `.env` and fill in `DEEPGRAM_API_KEY` and `VOICE_AGENT_ANTHROPIC_API_KEY`.
2. Run `make setup`.
3. Run `make dev`, open http://127.0.0.1:7860 and press **Appeler** (call).

## Compliance

The agent says it is an AI in its first sentence, all the data is fictional, and no audio is recorded unless you start it with `make dev ARGS=--record`. The project's legal, security and engineering rules are in [docs/project-rules.md](docs/project-rules.md).

## Limits

It books nothing: asked for an appointment, it says so and suggests a service, a stylist and the days that stylist works.

## License

[MIT](LICENSE)
