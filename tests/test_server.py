"""Tests for the local web server: the page, its status, and who may start a call."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from voice_agent.server import create_app
from voice_agent.spend import Provider, SpendGuard, SpendLedger

PORT = 7860
PAGE = f"http://127.0.0.1:{PORT}"
OFFER = {"sdp": "v=0\r\n", "type": "offer"}


class FakeCalls:
    def __init__(self) -> None:
        self.busy = False
        self.offers: list[tuple[str, str]] = []
        self.closed = False

    async def answer(self, sdp: str, sdp_type: str) -> dict[str, str]:
        self.offers.append((sdp, sdp_type))
        return {"sdp": "v=0 answer\r\n", "type": "answer", "pc_id": "pc-1"}

    async def close(self) -> None:
        self.closed = True


def make_guard(tmp_path: Path, deepgram: str = "20") -> SpendGuard:
    budgets = {Provider.ANTHROPIC: Decimal(20), Provider.DEEPGRAM: Decimal(deepgram)}
    return SpendGuard(SpendLedger(tmp_path / "spend.json"), budgets)


def client_for(calls: FakeCalls, guard: SpendGuard, *, recording: bool = False) -> TestClient:
    app = create_app(calls, guard, port=PORT, recording=recording, max_call_seconds=300)
    return TestClient(app, base_url=PAGE)


def test_the_page_is_served_and_discloses_the_ai(tmp_path: Path) -> None:
    client = client_for(FakeCalls(), make_guard(tmp_path))
    response = client.get("/")
    assert response.status_code == 200
    assert "intelligence artificielle" in response.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_the_status_reports_budgets_recording_and_the_limit(tmp_path: Path) -> None:
    status = client_for(FakeCalls(), make_guard(tmp_path), recording=True).get("/api/status")
    assert status.json() == {
        "call_in_progress": False,
        "calls_allowed": True,
        "recording": True,
        "max_call_seconds": 300,
        "budgets": [
            {
                "provider": "anthropic",
                "spent_usd": "0",
                "budget_usd": "20",
                "state": "ok",
                "notice": None,
            },
            {
                "provider": "deepgram",
                "spent_usd": "0",
                "budget_usd": "20",
                "state": "ok",
                "notice": None,
            },
        ],
    }


def test_an_offer_from_the_page_starts_a_call(tmp_path: Path) -> None:
    calls = FakeCalls()
    response = client_for(calls, make_guard(tmp_path)).post(
        "/api/offer", json=OFFER, headers={"Origin": PAGE}
    )
    assert response.status_code == 200
    assert response.json()["type"] == "answer"
    assert calls.offers == [("v=0\r\n", "offer")]


def test_another_website_cannot_start_a_call(tmp_path: Path) -> None:
    calls = FakeCalls()
    response = client_for(calls, make_guard(tmp_path)).post(
        "/api/offer", json=OFFER, headers={"Origin": "https://example.com"}
    )
    assert response.status_code == 403
    assert response.json()["error"] == "forbidden_origin"
    assert calls.offers == []


def test_only_local_host_names_are_answered(tmp_path: Path) -> None:
    client = client_for(FakeCalls(), make_guard(tmp_path))
    # A DNS-rebinding page reaches 127.0.0.1 under its own host name.
    assert client.get("/", headers={"Host": "attacker.example"}).status_code == 400
    assert client.get("/", headers={"Host": f"localhost:{PORT}"}).status_code == 200


def test_one_call_at_a_time(tmp_path: Path) -> None:
    calls = FakeCalls()
    calls.busy = True
    response = client_for(calls, make_guard(tmp_path)).post("/api/offer", json=OFFER)
    assert response.status_code == 409
    assert response.json()["error"] == "call_in_progress"
    assert calls.offers == []


def test_a_used_up_budget_refuses_new_calls_with_a_clear_message(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, deepgram="1")
    guard.record(Provider.DEEPGRAM, Decimal(1))
    calls = FakeCalls()
    client = client_for(calls, guard)
    response = client.post("/api/offer", json=OFFER, headers={"Origin": PAGE})
    assert response.status_code == 503
    body = response.json()
    assert body["error"] == "budget_exhausted"
    assert "Budget Deepgram épuisé : 1,00 $ dépensés sur 1,00 $" in body["message"]
    assert "DEEPGRAM_BUDGET_USD" in body["message"]
    assert calls.offers == []
    status = client.get("/api/status").json()
    assert status["calls_allowed"] is False


@pytest.mark.parametrize(
    "body",
    [
        {"sdp": "v=0\r\n", "type": "answer"},
        {"sdp": "", "type": "offer"},
        {"sdp": "v=0\r\n", "type": "offer", "pc_id": "someone-else"},
        {"type": "offer"},
    ],
)
def test_malformed_offers_are_rejected(tmp_path: Path, body: dict[str, str]) -> None:
    calls = FakeCalls()
    response = client_for(calls, make_guard(tmp_path)).post("/api/offer", json=body)
    assert response.status_code == 422
    assert calls.offers == []


def test_stopping_the_server_ends_the_call(tmp_path: Path) -> None:
    calls = FakeCalls()
    with client_for(calls, make_guard(tmp_path)) as client:
        client.get("/api/status")
    assert calls.closed


def test_no_api_documentation_is_exposed(tmp_path: Path) -> None:
    client = client_for(FakeCalls(), make_guard(tmp_path))
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
