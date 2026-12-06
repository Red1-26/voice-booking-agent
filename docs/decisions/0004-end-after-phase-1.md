# ADR-0004 — End the project after Phase 1

- Status: Accepted
- Date: 2026-12-04

## Context
The project was planned in four phases: a voice call from the browser (Phase 1), then booking through
tool use, an evaluation suite and a phone line through Twilio. Phase 1 is done: a spoken conversation
in French from the browser, every stage timed, with a spending guard and end-to-end tests on
synthetic audio. The owner decided to finish the project there.

## Decision
- The agent answers questions about the salon from `data/salon.toml` and books nothing. When a caller
  wants an appointment, it says so and points them to a service, a stylist and the days that stylist
  works.
- What only the later phases needed is removed: the booking rules of the salon file, the Twilio
  variables, `make eval` and the mentions of `evals/`.
- The project rules ([docs/project-rules.md](../project-rules.md)) stay as they are. Those written for later phases (inbound calls only,
  masked phone numbers, tools that validate their arguments) cost nothing while no code reaches them,
  and they still hold if the project is picked up again.
- ADR-0001 and ADR-0003 stay as written: their mentions of Twilio, tool calls and evaluations
  describe the plan at the time.

## Consequences
- No booking, no phone line and no evaluation suite. The README says that the agent books nothing.
- The published latency is that of the browser call.
- Picking up a later phase starts with an ADR of its own.
