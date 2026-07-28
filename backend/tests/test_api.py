from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app import main


class FakeChain:
    chain_available = True
    deployment = object()

    def __init__(self) -> None:
        self.state = {
            "collateral": "0",
            "debt": "0",
            "credit_limit": "0",
            "registered": False,
            "liquidated": False,
            "is_liquidatable": False,
        }
        self.macro = {
            "chain_available": True,
            "totalMinted": "10",
            "totalBurned": "2",
            "totalSupply": "8",
            "totalSubsidyMinted": "1",
            "totalAgents": 4,
            "totalLiquidations": 1,
            "totalDebt": "7",
            "default_rate": 0.25,
        }

    def set_credit_limit(self, agent: str, limit: int) -> str:
        self.state["credit_limit"] = limit
        return "0xabc"

    def liquidate(self, agent: str) -> str:
        self.state["liquidated"] = True
        return "0xdef"

    def get_agent_state(self, agent: str) -> dict[str, Any]:
        return dict(self.state)

    def get_macro(self) -> dict[str, Any]:
        return dict(self.macro)


def test_health_and_score(monkeypatch: Any) -> None:
    fake = FakeChain()
    monkeypatch.setattr(main, "chain_client", fake)
    client = TestClient(main.app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["chain_available"] is True

    payload = {
        "prior_repayments": 100,
        "prior_defaults": 0,
        "requested_amount": 50,
        "collateral": 500,
        "revenue_estimate": 250,
        "account_age": 90,
    }
    score = client.post("/agents/0xabc/score", json=payload)
    assert score.status_code == 200
    assert score.json()["credit_score"] >= 300


def test_credit_line_and_macro(monkeypatch: Any) -> None:
    fake = FakeChain()
    monkeypatch.setattr(main, "chain_client", fake)
    client = TestClient(main.app)
    payload = {
        "prior_repayments": 500 * 10**18,
        "prior_defaults": 0,
        "requested_amount": 50 * 10**18,
        "collateral": 2000 * 10**18,
        "revenue_estimate": 1000 * 10**18,
        "account_age": 365,
    }
    response = client.post("/agents/0xabc/credit-line", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["on_chain"] is True
    assert body["tx_hash"] == "0xabc"
    assert fake.state["credit_limit"] > 0

    macro = client.get("/macro")
    assert macro.status_code == 200
    assert macro.json()["totalMinted"] == "10"


def test_agent_state_and_liquidation(monkeypatch: Any) -> None:
    fake = FakeChain()
    monkeypatch.setattr(main, "chain_client", fake)
    client = TestClient(main.app)
    state = client.get("/agents/0xabc")
    assert state.status_code == 200
    assert state.json()["chain_available"] is True
    assert state.json()["collateral"] == "0"
    assert state.json()["debt"] == "0"
    assert state.json()["credit_limit"] == "0"

    liquidation = client.post("/agents/0xabc/liquidate")
    assert liquidation.status_code == 200
    assert liquidation.json()["tx_hash"] == "0xdef"
