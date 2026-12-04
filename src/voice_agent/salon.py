"""Load and validate the fictional salon described in ``data/salon.toml``.

The salon file is the single source of truth for everything the agent may tell a caller: services,
stylists, opening hours, policies, advice and common questions. Validation is strict on purpose: a
broken salon file must fail loudly at startup, never halfway through a phone call.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterator
from datetime import time
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Any, Final, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_SALON_PATH = Path(__file__).resolve().parents[2] / "data" / "salon.toml"

# The greeting's first sentence must tell callers they are talking to an AI (EU AI Act,
# Article 50; CLAUDE.md rule 1).
AI_DISCLOSURE = "intelligence artificielle"

# A sentence ends at . ! ? or … followed by a space. French puts a space *before* ? and !, so
# "vous ?" does not end a sentence; "vous ? Merci" does.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+")

_ID_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)*$"

# The salon is fictional: it has no address, phone number, email or website, and the agent says so
# when asked. These catch the usual written forms of such details, so that none slips into the
# salon file (CLAUDE.md rule 4 also forbids real phone numbers anywhere in the repo).
_CONTACT_DETAILS: Final = {
    # Eight digits or more, maybe after a +, maybe split by spaces, dots or dashes.
    "phone number": re.compile(r"\+?\d(?:[ .\-]?\d){7,}"),
    "email address": re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+"),
    "web address": re.compile(r"\bhttps?://|\bwww\.", re.IGNORECASE),
    "street address": re.compile(
        r"\b\d+(?: ?(?:bis|ter))?,? +"
        r"(?:rue|avenue|boulevard|place|allée|impasse|chemin|quai|route)\b",
        re.IGNORECASE,
    ),
    "postal code": re.compile(r"\b\d{5}\b"),
}


class Weekday(StrEnum):
    MONDAY = "monday"
    TUESDAY = "tuesday"
    WEDNESDAY = "wednesday"
    THURSDAY = "thursday"
    FRIDAY = "friday"
    SATURDAY = "saturday"
    SUNDAY = "sunday"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TimeRange(_Frozen):
    start: time
    end: time

    @model_validator(mode="after")
    def _start_before_end(self) -> TimeRange:
        if self.start >= self.end:
            raise ValueError(f"opening range {self.start}-{self.end} ends before it starts")
        return self


class BookingRules(_Frozen):
    slot_minutes: int = Field(gt=0, le=60)
    min_notice_minutes: int = Field(ge=0)
    max_days_ahead: int = Field(gt=0)


class Category(StrEnum):
    """The part of the salon's price list a service appears in."""

    WOMEN = "women"
    MEN = "men"
    CHILDREN = "children"


class Service(_Frozen):
    id: str = Field(pattern=_ID_PATTERN)
    category: Category
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)
    # What the price covers, in the order it happens.
    includes: tuple[str, ...] = Field(min_length=1)
    duration_minutes: int = Field(gt=0)
    price_eur: int = Field(ge=0)


class Stylist(_Frozen):
    id: str = Field(pattern=_ID_PATTERN)
    name: str = Field(min_length=1)  # first name only
    specialties: tuple[str, ...] = Field(min_length=1)
    services: tuple[str, ...] = Field(min_length=1)
    working_days: tuple[Weekday, ...] = Field(min_length=1)


class Policies(_Frozen):
    """The salon's rules, each told to callers as it is written."""

    lateness: str = Field(min_length=1)
    cancellation: str = Field(min_length=1)
    children: str = Field(min_length=1)
    accessibility: str = Field(min_length=1)


class Question(_Frozen):
    """A question callers often ask, with the salon's answer."""

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class Salon(_Frozen):
    name: str = Field(min_length=1)
    fictional: bool
    timezone: str
    greeting: str
    out_of_scope_topics: tuple[str, ...]
    booking: BookingRules
    opening_hours: dict[Weekday, tuple[TimeRange, ...]]
    services: tuple[Service, ...] = Field(min_length=1)
    stylists: tuple[Stylist, ...] = Field(min_length=1)
    policies: Policies
    advice: tuple[str, ...] = Field(min_length=1)  # practical advice before an appointment
    faq: tuple[Question, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_consistency(self) -> Salon:
        _check_demo_rules(self)
        _check_calendar(self)
        _check_catalogue(self)
        _check_no_contact_details(self)
        return self

    def service(self, service_id: str) -> Service:
        """Return a service by id, or raise ``KeyError``."""
        for candidate in self.services:
            if candidate.id == service_id:
                return candidate
        raise KeyError(service_id)

    def stylists_for(self, service: Service) -> tuple[Stylist, ...]:
        """The stylists who offer ``service``, in the file's order."""
        return tuple(stylist for stylist in self.stylists if service.id in stylist.services)

    def stylists_on(self, day: Weekday) -> tuple[Stylist, ...]:
        """The stylists who work on ``day``, in the file's order."""
        return tuple(stylist for stylist in self.stylists if day in stylist.working_days)


def find_contact_details(text: str) -> list[str]:
    """The kinds of contact details ``text`` seems to hold (a phone number, an address...)."""
    return [kind for kind, pattern in _CONTACT_DETAILS.items() if pattern.search(text)]


def first_sentence(text: str) -> str:
    """The first sentence of ``text``, with its closing punctuation."""
    return _SENTENCE_BREAK.split(text.strip(), maxsplit=1)[0]


def _minutes(value: time) -> int:
    return value.hour * 60 + value.minute


def _check_demo_rules(salon: Salon) -> None:
    if not salon.fictional:
        raise ValueError("this demo only runs with a fictional salon")
    if AI_DISCLOSURE not in first_sentence(salon.greeting).lower():
        raise ValueError(f"the greeting's first sentence must disclose the AI ('{AI_DISCLOSURE}')")
    try:
        ZoneInfo(salon.timezone)
    except ZoneInfoNotFoundError as error:
        raise ValueError(f"unknown timezone {salon.timezone!r}") from error


def _check_calendar(salon: Salon) -> None:
    missing = set(Weekday) - set(salon.opening_hours)
    if missing:
        raise ValueError(f"opening hours missing for: {sorted(missing)}")
    slot = salon.booking.slot_minutes
    for day, ranges in salon.opening_hours.items():
        ordered = sorted(ranges, key=lambda opening: opening.start)
        for earlier, later in pairwise(ordered):
            if later.start < earlier.end:
                raise ValueError(f"overlapping opening ranges on {day}")
        for opening in ordered:
            if _minutes(opening.start) % slot or _minutes(opening.end) % slot:
                raise ValueError(f"opening hours on {day} are not aligned to {slot}-minute slots")
        if ordered and not salon.stylists_on(day):
            raise ValueError(f"the salon opens on {day} but no stylist works that day")
    for stylist in salon.stylists:
        if len(set(stylist.working_days)) != len(stylist.working_days):
            raise ValueError(f"{stylist.id} lists a working day twice")
        closed = [day for day in stylist.working_days if not salon.opening_hours[day]]
        if closed:
            raise ValueError(f"{stylist.id} works on {closed[0]}, when the salon is closed")


def _check_catalogue(salon: Salon) -> None:
    service_ids = [service.id for service in salon.services]
    if len(service_ids) != len(set(service_ids)):
        raise ValueError("service ids must be unique")
    stylist_ids = [stylist.id for stylist in salon.stylists]
    if len(stylist_ids) != len(set(stylist_ids)):
        raise ValueError("stylist ids must be unique")
    slot = salon.booking.slot_minutes
    for service in salon.services:
        if service.duration_minutes % slot:
            raise ValueError(
                f"{service.id} lasts {service.duration_minutes} min, not a multiple of {slot}"
            )
    offered: set[str] = set()
    for stylist in salon.stylists:
        unknown = set(stylist.services) - set(service_ids)
        if unknown:
            raise ValueError(f"{stylist.id} offers unknown services: {sorted(unknown)}")
        offered.update(stylist.services)
    orphans = set(service_ids) - offered
    if orphans:
        raise ValueError(f"no stylist offers: {sorted(orphans)}")
    for category in Category:
        if not any(service.category is category for service in salon.services):
            raise ValueError(f"the price list has no service for {category}")


def _texts(value: Any, where: str = "") -> Iterator[tuple[str, str]]:
    """Every string in ``value``, a JSON dump of the salon, with where it is."""
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, dict):
        for key, item in cast(dict[str, Any], value).items():
            yield from _texts(item, f"{where}.{key}" if where else key)
    elif isinstance(value, list):
        for index, item in enumerate(cast(list[Any], value)):
            yield from _texts(item, f"{where}[{index}]")


def _check_no_contact_details(salon: Salon) -> None:
    for where, text in _texts(salon.model_dump(mode="json")):
        found = find_contact_details(text)
        if found:
            raise ValueError(f"{where} seems to hold a {found[0]}, but the salon is fictional")


def read_salon_file(path: Path = DEFAULT_SALON_PATH) -> dict[str, Any]:
    """Read the raw TOML document (tests use it to tweak a single field)."""
    with path.open("rb") as file:
        return tomllib.load(file)


def load_salon(path: Path = DEFAULT_SALON_PATH) -> Salon:
    """Load and validate the salon. Raises ``pydantic.ValidationError`` if it is invalid."""
    return Salon.model_validate(read_salon_file(path))
