"""Run the agent locally: ``make dev`` (or ``uv run python -m voice_agent``), then open the page.

Options:
    --port PORT   where the page is served, on 127.0.0.1 only (default 7860)
    --record      save each call's audio to recordings/, for the developer's own test calls
    --verbose     debug logs, transcripts included, on the console only (never written to disk)
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from voice_agent.startup import CallSetup, StartupError, load_call_setup

DEFAULT_PORT = 7860

# Libraries that log every network event at INFO.
_QUIET_LOGGERS = ("aioice", "aiortc", "httpx", "websockets")


@dataclass(frozen=True)
class Options:
    port: int
    record: bool
    verbose: bool


def parse_options(argv: Sequence[str] | None = None) -> Options:
    parser = argparse.ArgumentParser(
        prog="voice_agent",
        description="Talk to the Peigne Lunaire voice agent in your browser (local only).",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="default: %(default)s")
    parser.add_argument(
        "--record",
        action="store_true",
        help="save each call's audio to recordings/ (your own test calls only)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="debug logs on the console, transcripts included",
    )
    args = parser.parse_args(argv)
    port: int = args.port
    if not 1024 <= port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    return Options(port=port, record=bool(args.record), verbose=bool(args.verbose))


def configure_logging(*, verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    # Pipecat logs through loguru. Its DEBUG level shows what callers say: console only.
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if verbose else "INFO")


def serve(setup: CallSetup, *, port: int) -> None:
    # Imported here: loading Pipecat takes a while, and a configuration error should not wait.
    import uvicorn

    from voice_agent.call import CallManager
    from voice_agent.server import HOST, create_app

    app = create_app(
        CallManager(setup),
        setup.guard,
        port=port,
        recording=setup.recording,
        max_call_seconds=setup.limit.max_seconds,
    )
    print(f"Ready: open http://{HOST}:{port} in your browser. Ctrl+C stops the agent.")
    uvicorn.run(app, host=HOST, port=port, log_level="info", access_log=False)


def main(argv: Sequence[str] | None = None) -> int:
    options = parse_options(argv)
    configure_logging(verbose=options.verbose)
    try:
        setup = load_call_setup(record=options.record)
    except StartupError as error:
        print(f"Cannot start: {error}", file=sys.stderr)
        return 2
    setup.guard.log_state()
    if setup.recording:
        print("Recording is ON: every call's audio will be saved to recordings/.")
    print("Loading the voice pipeline (the first start can take half a minute)...")
    serve(setup, port=options.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
