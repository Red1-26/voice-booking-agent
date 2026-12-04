"""Tests for the fictional salon configuration in data/salon.toml."""

from __future__ import annotations

import copy
import re
from typing import Any

import pytest
from pydantic import ValidationError

from voice_agent.salon import (
    AI_DISCLOSURE,
    Salon,
    Weekday,
    find_contact_details,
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
        stylist["working_days"] = ["friday"]
    with pytest.raises(ValidationError, match="no stylist works"):
        Salon.model_validate(raw)


def test_a_stylist_works_only_when_the_salon_is_open(raw: dict[str, Any]) -> None:
    raw["stylists"][0]["working_days"].append("monday")
    with pytest.raises(ValidationError, match="monday, when the salon is closed"):
        Salon.model_validate(raw)


def test_a_working_day_listed_twice_is_rejected(raw: dict[str, Any]) -> None:
    raw["stylists"][0]["working_days"].append(raw["stylists"][0]["working_days"][0])
    with pytest.raises(ValidationError, match="twice"):
        Salon.model_validate(raw)


def test_each_part_of_the_price_list_needs_a_service(raw: dict[str, Any]) -> None:
    for service in raw["services"]:
        if service["category"] == "children":
            service["category"] = "women"
    with pytest.raises(ValidationError, match="no service for children"):
        Salon.model_validate(raw)


def test_the_stylists_of_a_service_and_of_a_day() -> None:
    salon = load_salon()
    assert [stylist.name for stylist in salon.stylists_for(salon.service("barbe"))] == ["Yanis"]
    assert [stylist.name for stylist in salon.stylists_on(Weekday.TUESDAY)] == ["Camille", "Inès"]
    assert salon.stylists_on(Weekday.MONDAY) == ()


def test_the_salon_has_no_address_or_phone_number_field(raw: dict[str, Any]) -> None:
    raw["address"] = "Quelque part"
    raw["phone"] = "Aucun"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Salon.model_validate(raw)


def put(raw: dict[str, Any], path: tuple[str | int, ...], value: str) -> None:
    """Set the value at ``path`` in the raw salon document."""
    target: Any = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


# Every value is fake: reserved example domains, impossible numbers, invented streets.
@pytest.mark.parametrize(
    ("path", "text", "where", "kind"),
    [
        (("faq", 0, "answer"), "Appelez le 00 00 00 00 00.", "faq[0].answer", "phone number"),
        (("advice", 0), "Écrivez à salon@example.com.", "advice[0]", "email address"),
        (
            ("services", 0, "description"),
            "Tout est sur www.example.org.",
            "services[0].description",
            "web address",
        ),
        (
            ("policies", "accessibility"),
            "Entrée au 12 rue Imaginaire.",
            "policies.accessibility",
            "street address",
        ),
        (("stylists", 0, "name"), "Camille, 00000 Nulle-Part", "stylists[0].name", "postal code"),
    ],
)
def test_contact_details_are_refused_anywhere_in_the_file(
    raw: dict[str, Any], path: tuple[str | int, ...], text: str, where: str, kind: str
) -> None:
    put(raw, path, text)
    with pytest.raises(ValidationError, match=re.escape(f"{where} seems to hold a {kind}")):
        Salon.model_validate(raw)


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("00 00 00 00 00", "phone number"),
        ("+00 0 00 00 00 00", "phone number"),
        ("00.00.00.00.00", "phone number"),
        ("0000000000", "phone number"),
        ("salon@example.com", "email address"),
        ("https://example.com", "web address"),
        ("WWW.example.org", "web address"),
        ("3 bis, avenue de la Lune", "street address"),
        ("12 rue Imaginaire", "street address"),
        ("00000 Nulle-Part", "postal code"),
    ],
)
def test_contact_details_are_found(text: str, kind: str) -> None:
    assert find_contact_details(text) == [kind]


@pytest.mark.parametrize(
    "text",
    [
        "mardi : 9 h 30 à 19 h",
        "La coupe junior s'adresse aux 12 à 16 ans.",
        "jusqu'à 24 heures avant, ou 48 heures pour un test",
        "Balayage : 2 h, 95 euros.",
        "nous sommes le jeudi 3 décembre 2026",
    ],
)
def test_ordinary_salon_text_is_not_taken_for_contact_details(text: str) -> None:
    assert find_contact_details(text) == []


def test_unknown_timezone_is_rejected(raw: dict[str, Any]) -> None:
    raw["timezone"] = "Europe/Atlantis"
    with pytest.raises(ValidationError, match="timezone"):
        Salon.model_validate(raw)
