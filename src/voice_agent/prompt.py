"""The system prompt: a template versioned in ``prompts/``, filled with the salon's data.

The template is French, like everything the agent says, and holds how the agent behaves. Two
placeholders, each required exactly once, receive what it knows: the whole salon file, written out
by ``describe_salon``, and the out-of-scope topics. The prompt and the salon file therefore cannot
drift apart, and the agent knows nothing about the salon that the file does not say.
``SystemPrompt.version`` identifies the exact text sent to the model; it is logged with every call
so that a latency result can be traced back to the prompt that produced it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from voice_agent.salon import Category, Salon, Service, Stylist, Weekday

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
# The parts of the price list, in the order the prompt gives them.
_PRICE_LISTS = {
    Category.WOMEN: "Prestations femme",
    Category.MEN: "Prestations homme",
    Category.CHILDREN: "Prestations enfant",
}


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
    """Everything the salon file says, written in French for the model.

    Each service names the stylists who offer it with their working days: since the demo books
    nothing, that is what a caller needs to choose a service, a stylist and a day.
    """
    policies = salon.policies
    sections = [
        f"Nom : {salon.name}, un salon de coiffure fictif. Il n'a ni adresse, ni numéro de "
        "téléphone, ni site internet.",
        _section(
            "Horaires d'ouverture et coiffeurs présents",
            [_opening_hours(salon, day) for day in Weekday],
        ),
        *(
            _section(title, [_service(salon, s) for s in salon.services if s.category is category])
            for category, title in _PRICE_LISTS.items()
        ),
        _section("Coiffeurs", [_stylist(salon, stylist) for stylist in salon.stylists]),
        f"## Retards\n{policies.lateness}",
        f"## Annulations\n{policies.cancellation}",
        f"## Enfants\n{policies.children}",
        f"## Accessibilité\n{policies.accessibility}",
        _section("Conseils avant un rendez-vous", salon.advice),
        _section("Questions fréquentes", [f"« {q.question} » {q.answer}" for q in salon.faq]),
    ]
    return "\n\n".join(sections)


def _section(title: str, items: Iterable[str]) -> str:
    return "\n".join([f"## {title}", *(f"- {item}" for item in items)])


def _opening_hours(salon: Salon, day: Weekday) -> str:
    ranges = salon.opening_hours[day]
    if not ranges:
        return f"{_DAY_NAMES[day]} : fermé"
    hours = ", puis ".join(f"{_clock(r.start)} à {_clock(r.end)}" for r in ranges)
    return f"{_DAY_NAMES[day]} : {hours}, avec {_join([s.name for s in salon.stylists_on(day)])}"


def _service(salon: Salon, service: Service) -> str:
    stylists = [
        f"{stylist.name} ({_join(_day_names(stylist.working_days))})"
        for stylist in salon.stylists_for(service)
    ]
    return (
        f"{service.label} : {_duration(service.duration_minutes)}, {service.price_eur} euros. "
        f"{_sentence(service.description)} Comprend : {_join(service.includes)}. "
        f"Avec {_join(stylists, last='ou')}."
    )


def _stylist(salon: Salon, stylist: Stylist) -> str:
    days = _join([f"le {day}" for day in _day_names(stylist.working_days)])
    services = _join([salon.service(service_id).label for service_id in stylist.services])
    return (
        f"{stylist.name} travaille {days}. Spécialités : {_join(stylist.specialties)}. "
        f"Prestations : {services}."
    )


def _day_names(days: Iterable[Weekday]) -> list[str]:
    """French day names, in the order of the week."""
    week = list(Weekday)
    return [_DAY_NAMES[day] for day in sorted(days, key=week.index)]


def _join(items: Sequence[str], last: str = "et") -> str:
    """A French list: ``a, b et c``."""
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} {last} {items[-1]}"


def _sentence(text: str) -> str:
    """``text`` with a full stop, unless it already ends a sentence."""
    text = text.strip()
    return text if text.endswith((".", "!", "?", "…")) else f"{text}."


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
