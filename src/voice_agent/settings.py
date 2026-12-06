"""Settings: the one place where the application reads its configuration and its secrets.

Values come from environment variables and from the git-ignored ``.env`` file. pydantic-settings
reads ``.env`` without exporting it to ``os.environ``, so the keys never reach child processes or
other tools started from the same shell. Secrets are ``SecretStr``: printing or logging the
settings shows ``**********`` instead of the value.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ENV_FILE = Path(".env")

# ANTHROPIC_API_KEY is the generic variable that other programs read by default. Under that name
# the agent's key could end up paying for their work, so the app reads its key under its own name
# and refuses the generic one.
LEGACY_ANTHROPIC_KEY = "ANTHROPIC_API_KEY"


class SettingsError(Exception):
    """The configuration is missing or invalid. The message never contains a secret value."""


class Settings(BaseSettings):
    """Configuration read from the environment and ``.env``. Build it with ``load_settings``."""

    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        # Variables this version does not read, such as the Twilio ones of an older .env, are fine.
        extra="ignore",
        frozen=True,
        # Never echo raw values, secrets included, in validation errors.
        hide_input_in_errors=True,
    )

    voice_agent_anthropic_api_key: SecretStr = SecretStr("")
    deepgram_api_key: SecretStr = SecretStr("")
    anthropic_budget_usd: Decimal = Field(default=Decimal(20), gt=0)
    deepgram_budget_usd: Decimal = Field(default=Decimal(20), gt=0)

    # Read only to refuse it: see LEGACY_ANTHROPIC_KEY.
    legacy_anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=LEGACY_ANTHROPIC_KEY, exclude=True, repr=False
    )

    @model_validator(mode="after")
    def _check_keys(self) -> Settings:
        # The legacy name first: an .env that still uses it lacks the new name too, and the
        # rename hint is the message that helps.
        legacy = self.legacy_anthropic_api_key
        if legacy is not None and legacy.get_secret_value().strip():
            raise ValueError(
                f"{LEGACY_ANTHROPIC_KEY} is set, in .env or in the environment. Rename it to "
                "VOICE_AGENT_ANTHROPIC_API_KEY in .env, or unset it in your shell: other programs "
                f"read {LEGACY_ANTHROPIC_KEY}, and none of them may use the agent's key."
            )
        keys = {
            "VOICE_AGENT_ANTHROPIC_API_KEY": self.voice_agent_anthropic_api_key,
            "DEEPGRAM_API_KEY": self.deepgram_api_key,
        }
        missing = [name for name, key in keys.items() if not key.get_secret_value().strip()]
        if missing:
            raise ValueError(
                f"missing or empty: {', '.join(missing)} (copy .env.example to .env and fill it in)"
            )
        return self


def load_settings(env_file: Path | None = DEFAULT_ENV_FILE) -> Settings:
    """Read the settings, or raise ``SettingsError`` with a message that shows no secret.

    ``env_file=None`` reads the environment only.
    """
    try:
        # _env_file is a documented pydantic-settings option that the generated signature lacks.
        return Settings(_env_file=env_file)  # pyright: ignore[reportCallIssue]
    except ValidationError as error:
        # ``from None``: the original error must not be chained into tracebacks or logs.
        raise SettingsError(_describe(error)) from None


def _describe(error: ValidationError) -> str:
    lines = ["Invalid settings (see .env.example):"]
    for detail in error.errors(include_url=False, include_input=False):
        context = detail.get("ctx") or {}
        reason = str(context.get("error") or detail["msg"])
        variable = "_".join(str(part) for part in detail["loc"]).upper()
        lines.append(f"- {variable}: {reason}" if variable else f"- {reason}")
    return "\n".join(lines)
