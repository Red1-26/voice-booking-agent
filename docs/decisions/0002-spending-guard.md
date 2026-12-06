# ADR-0002 — Estimate every request's cost and stop at a fixed budget

- Status: Accepted
- Date: 2026-12-03

## Context
The demo runs on the developer's own pay-as-you-go accounts, with a budget of 20 US dollars per
provider (Anthropic and Deepgram). A bug, a call left open or a long test session must not run up a
bill, and the app has to stop itself rather than rely on someone watching a provider dashboard.

The Anthropic key also needs a name of its own. `ANTHROPIC_API_KEY` is the generic variable that
other programs read by default: under that name, the agent's key could end up paying for their
work.

## Decision
- **One settings module.** `src/voice_agent/settings.py` is the only code that reads configuration
  and secrets, from the environment and the git-ignored `.env`, without exporting `.env` to the
  process environment. The Anthropic key is `VOICE_AGENT_ANTHROPIC_API_KEY`, passed explicitly to
  the client. The app refuses to start while `ANTHROPIC_API_KEY` is set. Error messages name
  variables, never values.
- **Pinned services.** The model (Claude Haiku 5.5), the Deepgram EU host, the speech-to-text model
  and the voice are constants in `src/voice_agent/providers.py`, not settings: changing one is a
  code change, made together with its price. This also keeps `ANTHROPIC_MODEL`, another generic
  variable, out of `.env`.
- **Prices.** `data/prices.toml` holds pay-as-you-go list prices, without promotional credits, each
  with the page it was read from and the day it was checked.
- **An estimate per request.** Anthropic: the token counts in each response's `usage`, at the
  long-context rates above the threshold, with cache writes at the dearer one-hour rate because the
  usage total does not say which duration was used. Deepgram speech-to-text: the seconds of audio
  streamed. Deepgram text-to-speech: the characters sent.
- **A ledger.** Running totals per provider in `var/spend.json` (git-ignored), rewritten atomically
  after every request. Each change re-reads the file under an operating-system lock, so every
  process that uses it (the agent, a script) adds to the same totals. Totals are cumulative;
  deleting the file starts again from zero. An unreadable ledger blocks every call: the guard
  fails closed.
- **Budgets.** `ANTHROPIC_BUDGET_USD` and `DEEPGRAM_BUDGET_USD`, 20 by default. At 80 % of a budget
  the app warns; at 100 % it refuses to start a call, with a message that names the budget and says
  how to raise or reset it, and a call in progress ends.
- **A call cap.** Every call lasts at most five minutes: a goodbye 15 seconds before the limit,
  then the hang-up, even if the goodbye is still being spoken.

## Consequences
- Estimates are not invoices. Billing granularity and rounding differ slightly, and promotional
  credits are ignored, so the estimate leans high.
- The request that crosses a budget is already paid for: a budget can be overshot by the cost of
  one request, a fraction of a cent at these prices.
- Changing the model or the voice needs a price entry; without one, the app refuses to start.
