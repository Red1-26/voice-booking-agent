# Project rules — voice-booking-agent

## What this is
A French-speaking voice agent that answers callers' questions for **Le Peigne Lunaire**, a *fictional* hair salon.
It does not book appointments: the project ends after Phase 1 (ADR-0004).
It is a non-commercial portfolio demo held to production standards: measured latency, end-to-end tests on
synthetic audio, and a GDPR / EU AI Act–aware design.

Code, comments, docs and commit messages are in **English**. Everything the agent *says* is in **French**.

## Stack
- Python ≥ 3.12, managed with **uv**. Package: `src/voice_agent/`.
- **Pipecat** for the real-time pipeline, in the browser over WebRTC (ADR-0001, ADR-0003).
- **Deepgram** Flux STT (`flux-general-multi`, language `fr`) and Flux TTS (a French catalogue voice).
- **Claude Haiku 5.5** (`claude-haiku-5-5`) through the Anthropic API, streaming.
- Pydantic for config and domain models; pytest; ruff (lint + format); pyright (strict).

## Commands
The Makefile and this table change together.

| Command | What it does |
| --- | --- |
| `make setup` | `uv sync` + install the pre-commit hooks |
| `make check` | lint + typecheck + test — run it before every commit |
| `make lint` | `ruff check` and `ruff format --check` |
| `make format` | auto-format and auto-fix |
| `make typecheck` | `pyright`, strict mode |
| `make test` | `pytest`, no network access |
| `make dev` | run the agent and its call page on http://127.0.0.1:7860 (`ARGS=--record`, `ARGS=--verbose`) |
| `make latency` | median latency of each stage and voice to voice, from `logs/timings.jsonl` (`ARGS="--exclude <call id>"`) |

## Non-negotiable rules (legal and data)
These rules are never relaxed. A change that would break one waits for the owner's decision.
1. **AI disclosure first.** The agent's first sentence says it is an AI. Never remove, delay or make it optional.
2. **Inbound only.** Never write code that places outbound calls or sends messages to people.
3. **No audio recording by default.** Recording exists only behind an explicit `--record` flag, for the
   developer's own test calls; files go to `recordings/` (git-ignored).
4. **Fictional data only** in the repo, tests, evals and committed logs. No real names, phone numbers or transcripts.
5. **Minimal collection.** The agent asks for a first name and a time slot. Never for a full name, email,
   date of birth or health information.
6. **Logs.** Mask phone numbers (keep the last 2 digits). Delete transcripts after `TRANSCRIPT_RETENTION_DAYS`
   (default 7).
7. **Deepgram.** Always use the EU endpoint (`api.eu.deepgram.com`) and `mip_opt_out=true` on every STT and
   TTS request.
8. **Out of scope.** Health, legal and payment questions get a polite refusal and the offer of a human.
9. **Voices.** Stock catalogue voices only. No voice cloning.

## Security
- Secrets come only from environment variables (see `.env.example`), read in one settings module
  (`src/voice_agent/settings.py`). Never print or log them.
- The Anthropic key is `VOICE_AGENT_ANTHROPIC_API_KEY`, passed explicitly to the client. Never use
  `ANTHROPIC_API_KEY` for the agent: other programs read that generic variable by default, and none
  of them may use the agent's key. The app refuses to start while it is set.
- Every paid request is estimated and recorded by the spending guard (`spend.py`, ADR-0002); new
  models or voices need a price in `data/prices.toml`, with its source and date.
- Caller speech is untrusted input. Tools validate every argument; never book a slot that the availability
  check did not return.
- Add a dependency only with a reason stated in the PR description.

## Engineering standards
- Type hints everywhere; `make check` must pass.
- Every module has tests. Unit tests never touch the network: fake Deepgram, replay recorded LLM
  responses.
- Keep latency instrumentation intact: each pipeline stage emits a timestamp (end of speech, final transcript,
  first LLM token, first TTS audio, audio played).
- Small PRs. Conventional commits (`feat:`, `fix:`, `chore:`, `docs:`, `test:`) whose body explains *why*.
- Architectural choices get an ADR in `docs/decisions/NNNN-title.md`.
- Prompts live in `prompts/` and are versioned like code.
- Never push to `main`: branch, PR, green CI, then merge.

## Layout
- `src/voice_agent/` — application code (`salon.py` loads and validates the salon, `call.py` runs a
  call, `server.py` serves the call page)
- `src/voice_agent/web/` — the call page (HTML, CSS, JavaScript), in French
- `tests/` — pytest; `tests/fixtures/` holds the end-to-end tests' synthetic caller lines and
  recorded Claude replies (each set with its source)
- `data/salon.toml` — the fictional salon, and all the agent knows about it (services, stylists,
  hours, policies, advice, FAQ, greeting): the system prompt is generated from it. No address or
  phone number
- `data/prices.toml` — list prices of the paid APIs, each with its source and date
- `var/` — local state, git-ignored (`spend.json`, the spending ledger)
- `logs/` — local logs, git-ignored (`timings.jsonl`: per-turn stage timestamps, never speech)
- `recordings/` — test-call audio, only with `--record`, git-ignored
- `docs/project-rules.md` — these rules
- `docs/decisions/` — ADRs
- `prompts/` — system prompts (`system.fr.md`), versioned like code
