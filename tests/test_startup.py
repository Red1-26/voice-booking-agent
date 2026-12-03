"""Tests for startup: everything is checked before the page is served, and nothing leaks."""

from __future__ import annotations

from pathlib import Path

import pytest

from voice_agent.__main__ import DEFAULT_PORT, main, parse_options
from voice_agent.settings import LEGACY_ANTHROPIC_KEY
from voice_agent.spend import SpendLedger
from voice_agent.startup import DEFAULT_RECORDINGS_DIR, StartupError, load_call_setup

ROOT = Path(__file__).resolve().parents[1]
ANTHROPIC_KEY = "fake-anthropic-key-for-tests"
DEEPGRAM_KEY = "fake-deepgram-key-for-tests"


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "VOICE_AGENT_ANTHROPIC_API_KEY",
        "DEEPGRAM_API_KEY",
        "ANTHROPIC_BUDGET_USD",
        "DEEPGRAM_BUDGET_USD",
        LEGACY_ANTHROPIC_KEY,
    ):
        monkeypatch.delenv(name, raising=False)


def env_file(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / ".env"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def valid_env(tmp_path: Path) -> Path:
    return env_file(
        tmp_path,
        f"VOICE_AGENT_ANTHROPIC_API_KEY={ANTHROPIC_KEY}",
        f"DEEPGRAM_API_KEY={DEEPGRAM_KEY}",
    )


def ledger(tmp_path: Path) -> SpendLedger:
    return SpendLedger(tmp_path / "var" / "spend.json")


def test_recording_is_off_unless_asked_for(tmp_path: Path) -> None:
    setup = load_call_setup(record=False, env_file=valid_env(tmp_path), ledger=ledger(tmp_path))
    assert setup.recordings_dir is None
    assert not setup.recording
    setup = load_call_setup(record=True, env_file=valid_env(tmp_path), ledger=ledger(tmp_path))
    assert setup.recordings_dir == DEFAULT_RECORDINGS_DIR


def test_recordings_go_to_a_git_ignored_folder() -> None:
    assert DEFAULT_RECORDINGS_DIR.parts == ("recordings",)
    assert "recordings/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_calls_are_capped_at_five_minutes(tmp_path: Path) -> None:
    setup = load_call_setup(record=False, env_file=valid_env(tmp_path), ledger=ledger(tmp_path))
    assert setup.limit.max_seconds == 300


def test_a_legacy_key_stops_the_app_without_showing_it(tmp_path: Path) -> None:
    path = env_file(
        tmp_path, f"{LEGACY_ANTHROPIC_KEY}={ANTHROPIC_KEY}", f"DEEPGRAM_API_KEY={DEEPGRAM_KEY}"
    )
    with pytest.raises(StartupError, match="Rename it to VOICE_AGENT_ANTHROPIC_API_KEY") as caught:
        load_call_setup(record=False, env_file=path, ledger=ledger(tmp_path))
    assert ANTHROPIC_KEY not in str(caught.value)
    assert DEEPGRAM_KEY not in str(caught.value)


def test_an_unreadable_ledger_stops_the_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The default ledger, var/spend.json, is relative to the working directory.
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "var" / "spend.json"
    path.parent.mkdir()
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(StartupError, match="delete it to count from zero"):
        load_call_setup(record=False, env_file=valid_env(tmp_path), ledger=None)


def test_the_command_line_defaults(tmp_path: Path) -> None:
    options = parse_options([])
    assert (options.port, options.record, options.verbose) == (DEFAULT_PORT, False, False)
    assert parse_options(["--record", "--port", "8000"]).record
    with pytest.raises(SystemExit):
        parse_options(["--port", "80"])


def test_main_reports_a_bad_configuration_and_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # No keys at all: the app names what is missing and stops before serving anything.
    monkeypatch.chdir(tmp_path)

    # Logging setup is global to the process: keep the test runner's.
    def keep_logging(*, verbose: bool) -> None:
        pass

    monkeypatch.setattr("voice_agent.__main__.configure_logging", keep_logging)
    assert main([]) == 2
    error = capsys.readouterr().err
    assert "Cannot start" in error
    assert "VOICE_AGENT_ANTHROPIC_API_KEY" in error
