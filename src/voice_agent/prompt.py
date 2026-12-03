"""The system prompt: a template versioned in ``prompts/``, filled with the salon's data.

The template is French, like everything the agent says. Two placeholders, each required exactly
once, receive the salon description and the out-of-scope topics from ``data/salon.toml``, so the
prompt and the salon file cannot drift apart. ``SystemPrompt.version`` identifies the exact text
sent to the model; it is logged with every call so that a latency or eval result can be traced
back to the prompt that produced it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from voice_agent.salon import Salon, Weekday

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "system.fr.md"

SALON_PLACEHOLDER = "{{salon}}"
OUT_OF_SCOPE_PLACEHOLDER = "{{out_of_scope}}"

_DAY_NAMES = {
    Weekday.MONDAY: "lundi",
    Weekday.TUESDAY: "mardi",
    Weekday.WEDNESDAY: "mercredi",
    Weekday.THURSDAY: "jeudi",
    Weekday.FRIDAY: "vendredi",
    Weekday.SATURDAY: "samedi",
    Weekday.SUNDAY: "dimanche",
}
_MONTH_NAMES = (
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
)


class PromptError(ValueError):
    """The prompt template is malformed."""


@dataclass(frozen=True)
class SystemPrompt:
    text: str
    # The first 12 hex digits of the SHA-256 of ``text``.
    version: str


def load_system_prompt(salon: Salon, path: Path = DEFAULT_PROMPT_PATH) -> SystemPrompt:
    """Read the template and fill it with the salon's data."""
    template = path.read_text(encoding="utf-8")
    for placeholder in (SALON_PLACEHOLDER, OUT_OF_SCOPE_PLACEHOLDER):
        if template.count(placeholder) != 1:
            raise PromptError(f"{path.name} must contain {placeholder} exactly once")
    text = (
        template.replace(OUT_OF_SCOPE_PLACEHOLDER, ", ".join(salon.out_of_scope_topics))
        .replace(SALON_PLACEHOLDER, describe_salon(salon))
        .strip()
    )
    version = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return SystemPrompt(text=text, version=version)


def describe_salon(salon: Salon) -> str:
    """The salon's opening hours, services and stylists, written in French for the model."""
    lines = [f"Nom : {salon.name} (salon fictif).", "", "Horaires d'ouverture :"]
    for day in Weekday:
        ranges = salon.opening_hours[day]
        hours = ", puis ".join(f"{_clock(r.start)} à {_clock(r.end)}" for r in ranges)
        lines.append(f"- {_DAY_NAMES[day]} : {hours or 'fermé'}")
    lines += ["", "Prestations (durée, prix) :"]
    for service in salon.services:
        duration = _duration(service.duration_minutes)
        lines.append(f"- {service.label} : {duration}, {service.price_eur} euros")
    lines += ["", "Coiffeurs :"]
    for stylist in salon.stylists:
        services = ", ".join(salon.service(service_id).label for service_id in stylist.services)
        line = f"- {stylist.name} : {services}."
        if stylist.days_off:
            days_off = " et ".join(_DAY_NAMES[day] for day in stylist.days_off)
            line += f" Ne travaille pas le {days_off}."
        lines.append(line)
    return "\n".join(lines)


def call_opening_note(salon: Salon, now: datetime) -> str:
    """A note that opens each call's context: today's date and time at the salon.

    It goes in the conversation rather than in the system prompt, so the system prompt stays
    identical from call to call. Anthropic needs the conversation to open with a user message,
    which this note is once Pipecat converts it.
    """
    local = now.astimezone(ZoneInfo(salon.timezone))
    weekday = _DAY_NAMES[list(Weekday)[local.weekday()]]
    day = "1er" if local.day == 1 else str(local.day)
    date = f"{weekday} {day} {_MONTH_NAMES[local.month - 1]} {local.year}"
    return (
        "Contexte (cette note ne vient pas de la personne qui appelle) : "
        f"nous sommes le {date} et il est {_clock(local.time())}, heure du salon."
    )


def _clock(value: time) -> str:
    return f"{value.hour} h" if value.minute == 0 else f"{value.hour} h {value.minute:02d}"


def _duration(minutes: int) -> str:
    if minutes < 60:
        return f"{minutes} minutes"
    hours, rest = divmod(minutes, 60)
    return f"{hours} h" if rest == 0 else f"{hours} h {rest:02d}"
