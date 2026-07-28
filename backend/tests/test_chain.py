from __future__ import annotations

from typing import Any

from app.chain import ChainClient


class _ValueFn:
    def __init__(self, value: Any) -> None:
        self._value = value

    def call(self) -> Any:
        return self._value


class _FakeCreditFunctions:
    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values

    def __getattr__(self, name: str) -> Any:
        mapping = {
            "collateral": "collateral",
            "debt": "debt",
            "creditLimit": "credit_limit",
            "registered": "registered",
            "liquidated": "liquidated",
            "isLiquidatable": "is_liquidatable",
            "totalAgents": "totalAgents",
            "totalLiquidations": "totalLiquidations",
            "totalDebt": "totalDebt",
        }
        if name not in mapping:
            raise AttributeError(name)

        key = mapping[name]

        def _fn(*_args: Any, **_kwargs: Any) -> _ValueFn:
            return _ValueFn(self._values[key])

        return _fn


class _FakeMarketFunctions:
    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values

    def __getattr__(self, name: str) -> Any:
        if name != "totalSubsidyMinted":
            raise AttributeError(name)

        def _fn(*_args: Any, **_kwargs: Any) -> _ValueFn:
            return _ValueFn(self._values["totalSubsidyMinted"])

        return _fn


class _FakeCoinFunctions:
    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values

    def __getattr__(self, name: str) -> Any:
        mapping = {
            "totalMinted": "totalMinted",
            "totalBurned": "totalBurned",
            "totalSupply": "totalSupply",
        }
        if name not in mapping:
            raise AttributeError(name)

        def _fn(*_args: Any, **_kwargs: Any) -> _ValueFn:
            return _ValueFn(self._values[mapping[name]])

        return _fn


class _FakeContract:
    def __init__(self, functions: Any) -> None:
        self.functions = functions


def _chain_client_with_contracts() -> ChainClient:
    client = ChainClient.__new__(ChainClient)
    client.chain_available = True
    client.w3 = None
    client.deployment = object()
    client._contracts = {
        "ComputeCoin": _FakeContract(
            _FakeCoinFunctions(
                {
                    "totalMinted": 12_402_142_857_142_857_142_857,
                    "totalBurned": 1_000_000_000_000_000_000_000,
                    "totalSupply": 11_402_142_857_142_857_142_857,
                }
            )
        ),
        "GPUComputeMarketplace": _FakeContract(
            _FakeMarketFunctions(
                {
                    "totalSubsidyMinted": 100_000_000_000_000_000_000,
                }
            )
        ),
        "AgentCreditProtocol": _FakeContract(
            _FakeCreditFunctions(
                {
                    "collateral": 3_000_000_000_000_000_000_000,
                    "debt": 1_000_000_000_000_000_000_000,
                    "credit_limit": 7_525_714_285_714_285_714_285,
                    "registered": True,
                    "liquidated": False,
                    "is_liquidatable": False,
                    "totalAgents": 2,
                    "totalLiquidations": 1,
                    "totalDebt": 1_000_000_000_000_000_000_000,
                }
            )
        ),
    }
    return client


def test_get_macro_serializes_wei_fields_as_strings() -> None:
    client = _chain_client_with_contracts()
    macro = client.get_macro()

    assert macro["chain_available"] is True
    assert macro["totalMinted"] == "12402142857142857142857"
    assert macro["totalBurned"] == "1000000000000000000000"
    assert macro["totalSupply"] == "11402142857142857142857"
    assert macro["totalSubsidyMinted"] == "100000000000000000000"
    assert macro["totalDebt"] == "1000000000000000000000"
    assert isinstance(macro["totalAgents"], int)
    assert isinstance(macro["totalLiquidations"], int)
    assert isinstance(macro["default_rate"], float)


def test_get_agent_state_serializes_wei_fields_as_strings() -> None:
    client = _chain_client_with_contracts()
    state = client.get_agent_state("0xabc")

    assert state["chain_available"] is True
    assert state["collateral"] == "3000000000000000000000"
    assert state["debt"] == "1000000000000000000000"
    assert state["credit_limit"] == "7525714285714285714285"
    assert state["registered"] is True
    assert state["liquidated"] is False
    assert state["is_liquidatable"] is False


def test_get_macro_and_agent_state_default_to_string_zeros() -> None:
    client = ChainClient.__new__(ChainClient)
    client.chain_available = False

    macro = client.get_macro()
    state = client.get_agent_state("0xabc")

    assert macro["totalMinted"] == "0"
    assert macro["totalBurned"] == "0"
    assert macro["totalSupply"] == "0"
    assert macro["totalSubsidyMinted"] == "0"
    assert macro["totalDebt"] == "0"
    assert state["collateral"] == "0"
    assert state["debt"] == "0"
    assert state["credit_limit"] == "0"
