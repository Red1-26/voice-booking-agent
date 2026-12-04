"""The stages of an answer that the timings log records, in the order they happen.

timing.py records them and latency.py reports on them. They live here so that reading the log
does not need Pipecat, which timing.py imports.
"""

from __future__ import annotations

from typing import Final

# See timing.py for the moment each stage marks.
STAGES: Final = ("end_of_speech", "final_transcript", "first_token", "first_audio", "audio_played")
