"""Tests for the fictional salon configuration in data/salon.toml."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from voice_agent.salon import (
    AI_DISCLOSURE,
    Salon,
    Weekday,
    first_sentence,
    load_salon,
    read_salon_file,
)


@pytest.fixture
def raw() -> dict[str, Any]:
    return copy.deepcopy(read_salon_file())


def test_default_salon_is_valid_and_fictional() -> None:
    salon = load_salon()
    assert salon.fictional
    assert salon.name == "Le Peigne Lunaire"


def test_the_greeting_discloses_the_ai_in_its_first_sentence() -> None:
    assert AI_DISCLOSURE in first_sentence(load_salon().greeting).lower()


def test_every_weekday_has_opening_hours() -> None:
    assert set(load_salon().opening_hours) == set(Weekday)


def test_service_lookup() -> None:
    salon = load_salon()
    assert salon.service("barbe").duration_minutes == 15
    with pytest.raises(KeyError):
        salon.service("manucure")


def test_greeting_without_ai_disclosure_is_rejected(raw: dict[str, Any]) -> None:
    raw["greeting"] = "Bonjour, salon du Peigne Lunaire, que puis-je faire pour vous ?"
    with pytest.raises(ValidationError, match="disclose"):
        Salon.model_validate(raw)


def test_a_disclosure_after_the_first_sentence_is_rejected(raw: dict[str, Any]) -> None:
    raw["greeting"] = "Bonjour, ici le Peigne Lunaire. Je suis une intelligence artificielle."
    with pytest.raises(ValidationError, match="first sentence"):
        Salon.model_validate(raw)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Bonjour ! Je suis une IA.", "Bonjour !"),
        # French puts a space before ? and !: that space does not end the sentence.
        ("Vous êtes bien au salon ? Oui.", "Vous êtes bien au salon ?"),
        ("Une phrase. Puis une autre.", "Une phrase."),
        ("Pas de point final", "Pas de point final"),
        ("Bien sûr… Ensuite.", "Bien sûr…"),
    ],
)
def test_first_sentence(text: str, expected: str) -> None:
    assert first_sentence(text) == expected


def test_real_business_is_rejected(raw: dict[str, Any]) -> None:
    raw["fictional"] = False
    with pytest.raises(ValidationError, match="fictional"):
        Salon.model_validate(raw)


def test_unknown_service_is_rejected(raw: dict[str, Any]) -> None:
    raw["stylists"][0]["services"].append("manucure")
    with pytest.raises(ValidationError, match="unknown services"):
        Salon.model_validate(raw)


def test_duration_must_fit_slots(raw: dict[str, Any]) -> None:
    raw["services"][0]["duration_minutes"] = 20
    with pytest.raises(ValidationError, match="multiple"):
        Salon.model_validate(raw)


def test_overlapping_opening_hours_are_rejected(raw: dict[str, Any]) -> None:
    raw["opening_hours"]["saturday"] = [
        {"start": "09:00", "end": "13:00"},
        {"start": "12:00", "end": "18:00"},
    ]
    with pytest.raises(ValidationError, match="overlapping"):
        Salon.model_validate(raw)


def test_open_day_needs_a_stylist(raw: dict[str, Any]) -> None:
    for stylist in raw["stylists"]:
        stylist["days_off"] = ["friday"]
    with pytest.raises(ValidationError, match="no stylist works"):
        Salon.model_validate(raw)


def test_unknown_timezone_is_rejected(raw: dict[str, Any]) -> None:
    raw["timezone"] = "Europe/Atlantis"
    with pytest.raises(ValidationError, match="timezone"):
        Salon.model_validate(raw)
