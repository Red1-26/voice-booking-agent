"""The paid services the agent uses, pinned in one place.

None of these comes from the environment: changing one is a code change, made in the same pull
request as its price in ``data/prices.toml``.
"""

from __future__ import annotations

from typing import Final

# Claude Haiku 5.5, as the project rules require. Deliberately not read from ANTHROPIC_MODEL,
# a generic variable that other programs read too.
CLAUDE_MODEL: Final = "claude-haiku-5-5"

# Given to the Anthropic client explicitly: left out, the SDK would follow ANTHROPIC_BASE_URL and
# could send the agent's key elsewhere.
ANTHROPIC_API_URL: Final = "https://api.anthropic.com"

# Deepgram's EU endpoint is mandatory for every request (project rules, rule 7). Flux streams over
# websockets: /v2/listen for speech-to-text, /v2/speak for text-to-speech.
DEEPGRAM_EU_HOST: Final = "api.eu.deepgram.com"
DEEPGRAM_STT_URL: Final = f"wss://{DEEPGRAM_EU_HOST}/v2/listen"
DEEPGRAM_TTS_URL: Final = f"wss://{DEEPGRAM_EU_HOST}/v2/speak"

# Flux multilingual speech-to-text, hinted to French.
DEEPGRAM_STT_MODEL: Final = "flux-general-multi"

# A stock French voice from Deepgram's catalogue (no cloning, project rules, rule 9), and the price
# list entry it is billed under.
DEEPGRAM_TTS_VOICE: Final = "flux-chloe-fr"
DEEPGRAM_TTS_PRICING: Final = "flux"
