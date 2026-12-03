"""Tests for the page's budget notices, in French."""

from __future__ import annotations

from decimal import Decimal

from voice_agent.notices import budget_notice, dollars
from voice_agent.spend import Provider, ProviderSpend


def test_no_notice_below_80_percent() -> None:
    assert budget_notice(ProviderSpend(Provider.ANTHROPIC, Decimal("15.99"), Decimal(20))) is None


def test_a_warning_from_80_percent() -> None:
    notice = budget_notice(ProviderSpend(Provider.ANTHROPIC, Decimal(16), Decimal(20)))
    assert notice == (
        "Attention : Anthropic (Claude) a consommé 16,00 $ sur un budget de 20,00 $ (80 %)."
    )


def test_a_used_up_budget_says_how_to_continue() -> None:
    notice = budget_notice(ProviderSpend(Provider.DEEPGRAM, Decimal("20.0042"), Decimal(20)))
    assert notice is not None
    assert notice.startswith("Budget Deepgram épuisé : 20,00 $ dépensés sur 20,00 $.")
    assert "Les nouveaux appels sont refusés." in notice
    assert "DEEPGRAM_BUDGET_USD" in notice
    assert "var/spend.json" in notice


def test_dollars_use_the_french_decimal_comma() -> None:
    assert dollars(Decimal("16.5")) == "16,50 $"
