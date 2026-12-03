"""Tests for the settings: where the keys come from, and that they never leak."""

from __future__ import annotations

import os
from decimal import Decimal
from pathlib import Path

import pytest

from voice_agent.settings import LEGACY_ANTHROPIC_KEY, Settings, SettingsError, load_settings

# Obviously fake values: the tests only check where they end up.
ANTHROPIC_KEY = "fake-anthropic-key-for-tests"
DEEPGRAM_KEY = "fake-deepgram-key-for-tests"

_VARIABLES = (
    "VOICE_AGENT_ANTHROPIC_API_KEY",
    "DEEPGRAM_API_KEY",
    "ANTHROPIC_BUDGET_USD",
    "DEEPGRAM_BUDGET_USD",
    LEGACY_ANTHROPIC_KEY,
)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The developer's own environment must not leak into these tests."""
    for name in _VARIABLES:
        monkeypatch.delenv(name, raising=False)


def env_file(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / ".env"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def valid_env_file(tmp_path: Path, *extra_lines: str) -> Path:
    return env_file(
        tmp_path,
        f"VOICE_AGENT_ANTHROPIC_API_KEY={ANTHROPIC_KEY}",
        f"DEEPGRAM_API_KEY={DEEPGRAM_KEY}",
        *extra_lines,
    )


def test_keys_and_default_budgets_come_from_the_env_file(tmp_path: Path) -> None:
    settings = load_settings(valid_env_file(tmp_path))
    assert settings.voice_agent_anthropic_api_key.get_secret_value() == ANTHROPIC_KEY
    assert settings.deepgram_api_key.get_secret_value() == DEEPGRAM_KEY
    assert settings.anthropic_budget_usd == Decimal(20)
    assert settings.deepgram_budget_usd == Decimal(20)


def test_settings_read_only_the_documented_variables() -> None:
    assert set(Settings.model_fields) == {
        "voice_agent_anthropic_api_key",
        "deepgram_api_key",
        "anthropic_budget_usd",
        "deepgram_budget_usd",
        "legacy_anthropic_api_key",
    }


def test_the_env_file_is_not_exported_to_the_process_environment(tmp_path: Path) -> None:
    load_settings(valid_env_file(tmp_path))
    assert "VOICE_AGENT_ANTHROPIC_API_KEY" not in os.environ
    assert "DEEPGRAM_API_KEY" not in os.environ


def test_environment_variables_take_precedence_over_the_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPGRAM_BUDGET_USD", "7.5")
    settings = load_settings(valid_env_file(tmp_path, "DEEPGRAM_BUDGET_USD=3"))
    assert settings.deepgram_budget_usd == Decimal("7.5")


def test_works_from_the_environment_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICE_AGENT_ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    monkeypatch.setenv("DEEPGRAM_API_KEY", DEEPGRAM_KEY)
    assert load_settings(None).deepgram_api_key.get_secret_value() == DEEPGRAM_KEY


def test_secrets_are_masked_when_printed_or_serialised(tmp_path: Path) -> None:
    settings = load_settings(valid_env_file(tmp_path))
    for text in (repr(settings), str(settings), settings.model_dump_json()):
        assert ANTHROPIC_KEY not in text
        assert DEEPGRAM_KEY not in text


@pytest.mark.parametrize("line", ["VOICE_AGENT_ANTHROPIC_API_KEY=", "# no Anthropic key at all"])
def test_a_missing_key_is_named_without_showing_the_other_secrets(
    tmp_path: Path, line: str
) -> None:
    path = env_file(tmp_path, line, f"DEEPGRAM_API_KEY={DEEPGRAM_KEY}")
    with pytest.raises(SettingsError) as caught:
        load_settings(path)
    message = str(caught.value)
    assert "missing or empty: VOICE_AGENT_ANTHROPIC_API_KEY (copy .env.example" in message
    assert DEEPGRAM_KEY not in message
    # The validation error, which could carry raw input, is not chained either.
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


def test_the_legacy_key_name_is_refused_with_a_rename_hint(tmp_path: Path) -> None:
    path = env_file(
        tmp_path, f"{LEGACY_ANTHROPIC_KEY}={ANTHROPIC_KEY}", f"DEEPGRAM_API_KEY={DEEPGRAM_KEY}"
    )
    with pytest.raises(SettingsError, match="Rename it to VOICE_AGENT_ANTHROPIC_API_KEY") as caught:
        load_settings(path)
    assert ANTHROPIC_KEY not in str(caught.value)
    assert DEEPGRAM_KEY not in str(caught.value)


def test_the_legacy_key_is_refused_even_next_to_the_new_one(tmp_path: Path) -> None:
    path = valid_env_file(tmp_path, f"{LEGACY_ANTHROPIC_KEY}={ANTHROPIC_KEY}")
    with pytest.raises(SettingsError, match=LEGACY_ANTHROPIC_KEY):
        load_settings(path)


def test_the_legacy_key_in_the_shell_environment_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LEGACY_ANTHROPIC_KEY, ANTHROPIC_KEY)
    with pytest.raises(SettingsError, match=LEGACY_ANTHROPIC_KEY):
        load_settings(valid_env_file(tmp_path))


def test_an_empty_legacy_line_is_tolerated(tmp_path: Path) -> None:
    load_settings(valid_env_file(tmp_path, f"{LEGACY_ANTHROPIC_KEY}="))


def test_budgets_can_be_changed(tmp_path: Path) -> None:
    path = valid_env_file(tmp_path, "ANTHROPIC_BUDGET_USD=5.50", "DEEPGRAM_BUDGET_USD=12")
    settings = load_settings(path)
    assert settings.anthropic_budget_usd == Decimal("5.50")
    assert settings.deepgram_budget_usd == Decimal(12)


@pytest.mark.parametrize("value", ["0", "-1", "twenty"])
def test_an_invalid_budget_is_refused(tmp_path: Path, value: str) -> None:
    with pytest.raises(SettingsError, match="ANTHROPIC_BUDGET_USD"):
        load_settings(valid_env_file(tmp_path, f"ANTHROPIC_BUDGET_USD={value}"))


def test_variables_that_are_no_longer_read_do_not_break_startup(tmp_path: Path) -> None:
    # An older .env. The EU host, the opt-out and the model are pinned in code, and recording
    # only starts with --record, so none of these can switch anything.
    path = valid_env_file(
        tmp_path,
        "DEEPGRAM_HOST=api.deepgram.com",
        "DEEPGRAM_MIP_OPT_OUT=false",
        "ANTHROPIC_MODEL=another-model",
        "RECORD_AUDIO=true",
        "TWILIO_ACCOUNT_SID=fake",
    )
    load_settings(path)
