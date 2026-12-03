"""What the call page tells the person testing the agent, in French.

These are written notices, shown on the page: the agent never speaks them. A budget warning is
not spoken because it concerns the developer's bill, not the caller.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Final

from voice_agent.spend import BudgetState, Provider, ProviderSpend

_PROVIDER_NAMES: Final = {Provider.ANTHROPIC: "Anthropic (Claude)", Provider.DEEPGRAM: "Deepgram"}

CALL_IN_PROGRESS: Final = "Un appel est déjà en cours : une seule conversation à la fois."
FORBIDDEN_ORIGIN: Final = "Requête refusée : elle ne vient pas de la page de l'agent."
CALL_ENDING_SOON: Final = (
    "L'appel se termine dans quelques secondes : la durée maximale est de 5 minutes."
)
TIME_LIMIT_REACHED: Final = "Appel terminé : la durée maximale de 5 minutes est atteinte."
LEDGER_UNWRITABLE: Final = (
    "Appel interrompu : impossible d'enregistrer les dépenses dans var/spend.json. "
    "Consultez la console."
)


def dollars(amount: Decimal) -> str:
    return f"{amount:.2f}".replace(".", ",") + " $"


def budget_notice(spend: ProviderSpend) -> str | None:
    """The page's notice for a provider at or above 80 % of its budget, else ``None``."""
    name = _PROVIDER_NAMES[spend.provider]
    spent, budget = dollars(spend.spent_usd), dollars(spend.budget_usd)
    if spend.state is BudgetState.EXHAUSTED:
        return (
            f"Budget {name} épuisé : {spent} dépensés sur {budget}. Les nouveaux appels sont "
            f"refusés. Pour continuer, augmentez {spend.provider.budget_variable} dans .env, ou "
            "supprimez var/spend.json pour repartir de zéro."
        )
    if spend.state is BudgetState.WARNING:
        percent = round(spend.ratio * 100)
        return f"Attention : {name} a consommé {spent} sur un budget de {budget} ({percent} %)."
    return None
