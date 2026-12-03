"""Spending guard: a running total per provider, a warning at 80 % and a hard stop at 100 %.

Totals live in ``var/spend.json`` (git-ignored), so they survive restarts. They are cumulative:
deleting the file starts counting from zero again. The guard fails closed: if the file cannot be
read, no call starts.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Any

from voice_agent.settings import Settings

logger = logging.getLogger(__name__)

DEFAULT_LEDGER_PATH = Path("var") / "spend.json"
WARNING_RATIO = Decimal("0.8")
_LEDGER_VERSION = 1


class Provider(StrEnum):
    ANTHROPIC = "anthropic"
    DEEPGRAM = "deepgram"

    @property
    def budget_variable(self) -> str:
        """The environment variable that sets this provider's budget."""
        return f"{self.name}_BUDGET_USD"


class BudgetState(StrEnum):
    OK = "ok"
    WARNING = "warning"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True)
class ProviderSpend:
    provider: Provider
    spent_usd: Decimal
    budget_usd: Decimal

    @property
    def ratio(self) -> Decimal:
        return self.spent_usd / self.budget_usd

    @property
    def state(self) -> BudgetState:
        if self.spent_usd >= self.budget_usd:
            return BudgetState.EXHAUSTED
        if self.spent_usd >= self.budget_usd * WARNING_RATIO:
            return BudgetState.WARNING
        return BudgetState.OK

    def describe(self) -> str:
        return (
            f"{self.provider.value} has spent ${self.spent_usd:.4f} "
            f"of its ${self.budget_usd:.2f} budget ({self.ratio:.0%})"
        )


class LedgerError(Exception):
    """The ledger cannot be read or written. No call may start until it is fixed or deleted."""


class BudgetExhaustedError(Exception):
    """A provider's budget is used up: no new call may start."""

    def __init__(self, spend: ProviderSpend, ledger_path: Path) -> None:
        super().__init__(
            f"Budget used up: {spend.describe()}. New calls are refused. Raise "
            f"{spend.provider.budget_variable} in .env, or delete {ledger_path} to count from zero."
        )
        self.spend = spend


class SpendLedger:
    """Running totals per provider, written to disk after every change."""

    def __init__(self, path: Path = DEFAULT_LEDGER_PATH) -> None:
        self.path = path
        self._totals = self._load()

    def total(self, provider: Provider) -> Decimal:
        return self._totals[provider]

    def add(self, provider: Provider, cost_usd: Decimal) -> Decimal:
        """Add a cost to a provider's total, save the ledger and return the new total."""
        if cost_usd < 0:
            raise ValueError("a cost cannot be negative")
        self._totals[provider] += cost_usd
        self._save()
        return self._totals[provider]

    def _load(self) -> dict[Provider, Decimal]:
        totals = dict.fromkeys(Provider, Decimal(0))
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return totals
        except OSError as error:
            raise LedgerError(f"cannot read {self.path}: {error}") from error
        try:
            document: Any = json.loads(text)
            if document["version"] != _LEDGER_VERSION:
                raise ValueError(f"unknown ledger version {document['version']!r}")
            for provider in Provider:
                total = Decimal(document["totals_usd"][provider.value])
                if not total.is_finite() or total < 0:
                    raise ValueError(f"invalid total for {provider.value}")
                totals[provider] = total
        except (ValueError, KeyError, TypeError, InvalidOperation) as error:
            raise LedgerError(
                f"{self.path} is unreadable ({error!r}). Fix it, or delete it to count from zero."
            ) from error
        return totals

    def _save(self) -> None:
        document = {
            "version": _LEDGER_VERSION,
            "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "totals_usd": {provider.value: str(total) for provider, total in self._totals.items()},
        }
        # Write a temporary file, then rename it over the ledger: a crash mid-write cannot leave
        # a truncated ledger behind.
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            temporary.replace(self.path)
        except OSError as error:
            raise LedgerError(f"cannot write {self.path}: {error}") from error


class SpendGuard:
    """Applies the budgets to the ledger: warn at 80 %, refuse new calls at 100 %."""

    def __init__(self, ledger: SpendLedger, budgets: Mapping[Provider, Decimal]) -> None:
        missing = set(Provider) - set(budgets)
        if missing:
            raise ValueError(f"no budget for {sorted(missing)}")
        if any(budget <= 0 for budget in budgets.values()):
            raise ValueError("budgets must be positive")
        self.ledger = ledger
        self._budgets = dict(budgets)

    @classmethod
    def from_settings(cls, settings: Settings, ledger: SpendLedger) -> SpendGuard:
        budgets = {
            Provider.ANTHROPIC: settings.anthropic_budget_usd,
            Provider.DEEPGRAM: settings.deepgram_budget_usd,
        }
        return cls(ledger, budgets)

    def spend(self, provider: Provider) -> ProviderSpend:
        return ProviderSpend(provider, self.ledger.total(provider), self._budgets[provider])

    def snapshot(self) -> tuple[ProviderSpend, ...]:
        return tuple(self.spend(provider) for provider in Provider)

    def ensure_call_allowed(self) -> None:
        """Raise ``BudgetExhaustedError`` if any provider's budget is used up."""
        for spend in self.snapshot():
            if spend.state is BudgetState.EXHAUSTED:
                raise BudgetExhaustedError(spend, self.ledger.path)

    def record(self, provider: Provider, cost_usd: Decimal) -> ProviderSpend:
        """Add one request's cost, logging when the provider crosses 80 % and then 100 %."""
        before = self.spend(provider).state
        self.ledger.add(provider, cost_usd)
        after = self.spend(provider)
        if after.state is not before:
            _log_state(after)
        return after

    def log_state(self) -> None:
        """Log every provider at or above 80 % of its budget, for instance at startup."""
        for spend in self.snapshot():
            _log_state(spend)


def _log_state(spend: ProviderSpend) -> None:
    if spend.state is BudgetState.WARNING:
        logger.warning("Budget warning: %s.", spend.describe())
    elif spend.state is BudgetState.EXHAUSTED:
        logger.error("Budget used up: %s. New calls are refused.", spend.describe())
