"""The local web server: the call page, its status, and the WebRTC offer that starts a call.

It listens on 127.0.0.1 only and answers only to the hosts ``127.0.0.1`` and ``localhost``, which
defeats DNS rebinding. Requests that change something must come from the page itself (checked
with the ``Origin`` header), so another website open in the same browser cannot start a call.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final, Literal, Protocol

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from voice_agent.notices import CALL_IN_PROGRESS, FORBIDDEN_ORIGIN, budget_notice
from voice_agent.spend import BudgetExhaustedError, SpendGuard

logger = logging.getLogger(__name__)

HOST: Final = "127.0.0.1"
WEB_DIR: Final = Path(__file__).resolve().parent / "web"

_NO_STORE: Final = {"Cache-Control": "no-store"}


class CallRunner(Protocol):
    """Starts calls from WebRTC offers, one at a time."""

    @property
    def busy(self) -> bool: ...

    async def answer(self, sdp: str, sdp_type: str) -> dict[str, str]: ...

    async def close(self) -> None: ...


class Offer(BaseModel):
    """The browser's SDP offer. Candidates are gathered before it is sent (no trickle ICE)."""

    model_config = ConfigDict(extra="forbid")

    sdp: str = Field(min_length=1, max_length=100_000)
    type: Literal["offer"]


def _error(status: int, code: str, message: str | None) -> JSONResponse:
    return JSONResponse({"error": code, "message": message}, status_code=status, headers=_NO_STORE)


def create_app(
    calls: CallRunner,
    guard: SpendGuard,
    *,
    port: int,
    recording: bool,
    max_call_seconds: float,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        yield
        await calls.close()

    app = FastAPI(
        title="Le Peigne Lunaire voice agent",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost"])
    page_origins = {f"http://{HOST}:{port}", f"http://localhost:{port}"}
    offer_lock = asyncio.Lock()

    @app.middleware("http")
    async def only_the_page_may_change_things(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method not in {"GET", "HEAD"}:
            origin = request.headers.get("origin")
            # Browsers always send Origin on a POST; tools on this machine may leave it out.
            if origin is not None and origin not in page_origins:
                return _error(403, "forbidden_origin", FORBIDDEN_ORIGIN)
        return await call_next(request)

    @app.get("/", include_in_schema=False)
    async def page() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers=_NO_STORE)

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/api/status")
    async def status() -> JSONResponse:
        budgets = [
            {
                "provider": spend.provider.value,
                "spent_usd": str(spend.spent_usd),
                "budget_usd": str(spend.budget_usd),
                "state": spend.state.value,
                "notice": budget_notice(spend),
            }
            for spend in guard.snapshot()
        ]
        try:
            guard.ensure_call_allowed()
            calls_allowed = True
        except BudgetExhaustedError:
            calls_allowed = False
        return JSONResponse(
            {
                "call_in_progress": calls.busy,
                "calls_allowed": calls_allowed,
                "recording": recording,
                "max_call_seconds": max_call_seconds,
                "budgets": budgets,
            },
            headers=_NO_STORE,
        )

    @app.post("/api/offer")
    async def offer(offer: Offer) -> JSONResponse:
        async with offer_lock:
            if calls.busy:
                return _error(409, "call_in_progress", CALL_IN_PROGRESS)
            try:
                guard.ensure_call_allowed()
            except BudgetExhaustedError as error:
                logger.error("%s", error)
                return _error(503, "budget_exhausted", budget_notice(error.spend))
            answer = await calls.answer(offer.sdp, offer.type)
        return JSONResponse(answer, headers=_NO_STORE)

    return app
