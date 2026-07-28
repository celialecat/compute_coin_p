from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from eth_account import Account
from web3 import HTTPProvider, Web3
from web3.contract import Contract

from .config import Settings


@dataclass(frozen=True)
class DeploymentState:
    compute_coin: str
    marketplace: str
    credit: str
    oracle: str | None = None
    marketplace_oracle: str | None = None
    market_rate_per_hour_cc: int | None = None
    rpc_url: str | None = None

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> DeploymentState:
        return cls(
            compute_coin=str(data["computeCoin"]),
            marketplace=str(data["marketplace"]),
            credit=str(data["credit"]),
            oracle=str(data.get("oracle")) if data.get("oracle") is not None else None,
            marketplace_oracle=str(data.get("marketplaceOracle"))
            if data.get("marketplaceOracle") is not None
            else None,
            market_rate_per_hour_cc=int(data["marketRatePerHourCC"])
            if data.get("marketRatePerHourCC") is not None
            else None,
            rpc_url=str(data.get("rpcUrl")) if data.get("rpcUrl") is not None else None,
        )


def _wei_string(value: Any) -> str:
    return str(int(value))


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_contracts_root() -> Path:
    return _repo_root().parent / "contracts"


def _abi_path(contracts_root: str | Path, contract_name: str) -> Path:
    return Path(contracts_root) / "out" / f"{contract_name}.sol" / f"{contract_name}.json"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return cast(dict[str, Any], json.load(handle))


def load_deployment(path: str) -> DeploymentState | None:
    deployment_path = Path(path)
    data = _load_json(deployment_path)
    if data is None:
        return None
    return DeploymentState.from_mapping(data)


def load_abi(contracts_root: str | Path, contract_name: str) -> list[dict[str, Any]] | None:
    data = _load_json(_abi_path(contracts_root, contract_name))
    if data is None:
        return None
    return cast(list[dict[str, Any]], data["abi"])


class ChainClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.deployment = load_deployment(self.settings.deployment_path)
        self.chain_available = False
        self.w3: Web3 | None = None
        self.oracle_account = Account.from_key(self.settings.oracle_private_key)
        self._contracts: dict[str, Contract] = {}

        if self.deployment is None:
            self.deployment = self._deployment_from_env()
        if self.deployment is None:
            return

        provider = HTTPProvider(self.settings.rpc_url, request_kwargs={"timeout": 5})
        w3 = Web3(provider)
        if not w3.is_connected():
            return

        self.w3 = w3
        self.chain_available = True

        contracts_root = Path(self.settings.contracts_root)
        for name in ("ComputeCoin", "GPUComputeMarketplace", "AgentCreditProtocol"):
            abi = load_abi(contracts_root, name)
            if abi is None:
                self.chain_available = False
                return
            address = getattr(self.deployment, self._deployment_key_for_contract(name))
            self._contracts[name] = w3.eth.contract(
                address=w3.to_checksum_address(address),
                abi=abi,
            )

    def _deployment_from_env(self) -> DeploymentState | None:
        compute_coin = self._address_from_env("COMPUTE_COIN_ADDRESS")
        marketplace = self._address_from_env("MARKETPLACE_ADDRESS")
        credit = self._address_from_env("CREDIT_ADDRESS")
        if compute_coin and marketplace and credit:
            return DeploymentState(
                compute_coin=compute_coin,
                marketplace=marketplace,
                credit=credit,
                oracle=self._address_from_env("ORACLE_ADDRESS"),
                marketplace_oracle=self._address_from_env("MARKETPLACE_ORACLE_ADDRESS"),
                market_rate_per_hour_cc=self._int_from_env("MARKET_RATE_PER_HOUR_CC"),
                rpc_url=self.settings.rpc_url,
            )
        return None

    @staticmethod
    def _deployment_key_for_contract(contract_name: str) -> str:
        mapping = {
            "ComputeCoin": "compute_coin",
            "GPUComputeMarketplace": "marketplace",
            "AgentCreditProtocol": "credit",
        }
        return mapping[contract_name]

    @staticmethod
    def _address_from_env(name: str) -> str | None:
        from os import getenv

        value = getenv(name)
        return value if value else None

    @staticmethod
    def _int_from_env(name: str) -> int | None:
        from os import getenv

        value = getenv(name)
        return int(value) if value else None

    def contract(self, name: str) -> Contract:
        if not self.chain_available:
            raise RuntimeError("chain unavailable")
        return self._contracts[name]

    def sign_and_send(self, tx: dict[str, Any]) -> str:
        if not self.chain_available or self.w3 is None:
            raise RuntimeError("chain unavailable")
        gas_price = self.w3.eth.gas_price
        tx_with_defaults = {
            "chainId": self.w3.eth.chain_id,
            "nonce": self.w3.eth.get_transaction_count(self.oracle_account.address),
            "maxFeePerGas": gas_price * 2,
            "maxPriorityFeePerGas": gas_price,
            **tx,
        }
        signed = self.w3.eth.account.sign_transaction(tx_with_defaults, self.oracle_account.key)
        tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        if receipt["status"] != 1:
            raise RuntimeError("transaction failed")
        return tx_hash.hex()

    def call_contract(self, contract_name: str, fn_name: str, *args: Any) -> Any:
        contract = self.contract(contract_name)
        fn = getattr(contract.functions, fn_name)
        return fn(*args).call()

    def set_credit_limit(self, agent: str, limit: int) -> str:
        contract = self.contract("AgentCreditProtocol")
        assert self.w3 is not None
        tx = cast(
            Any,
            contract.functions.setCreditLimit(
                Web3.to_checksum_address(agent),
                int(limit),
            ).build_transaction(
                {
                    "from": self.oracle_account.address,
                    "nonce": self.w3.eth.get_transaction_count(self.oracle_account.address),
                }
            ),
        )
        return self.sign_and_send(tx)

    def liquidate(self, agent: str) -> str:
        contract = self.contract("AgentCreditProtocol")
        assert self.w3 is not None
        tx = cast(
            Any,
            contract.functions.liquidate(Web3.to_checksum_address(agent)).build_transaction(
                {
                    "from": self.oracle_account.address,
                    "nonce": self.w3.eth.get_transaction_count(self.oracle_account.address),
                }
            ),
        )
        return self.sign_and_send(tx)

    def get_agent_state(self, agent: str) -> dict[str, Any]:
        if not self.chain_available:
            return {
                "chain_available": False,
                "collateral": "0",
                "debt": "0",
                "credit_limit": "0",
                "registered": False,
                "liquidated": False,
                "is_liquidatable": False,
            }
        checksum_agent = self.w3.to_checksum_address(agent) if self.w3 else agent
        credit = self.contract("AgentCreditProtocol")
        return {
            "chain_available": True,
            "collateral": _wei_string(credit.functions.collateral(checksum_agent).call()),
            "debt": _wei_string(credit.functions.debt(checksum_agent).call()),
            "credit_limit": _wei_string(credit.functions.creditLimit(checksum_agent).call()),
            "registered": bool(credit.functions.registered(checksum_agent).call()),
            "liquidated": bool(credit.functions.liquidated(checksum_agent).call()),
            "is_liquidatable": bool(credit.functions.isLiquidatable(checksum_agent).call()),
        }

    def get_macro(self) -> dict[str, Any]:
        if not self.chain_available:
            return {
                "chain_available": False,
                "totalMinted": "0",
                "totalBurned": "0",
                "totalSupply": "0",
                "totalSubsidyMinted": "0",
                "totalAgents": 0,
                "totalLiquidations": 0,
                "totalDebt": "0",
                "default_rate": 0.0,
            }
        cc = self.contract("ComputeCoin")
        marketplace = self.contract("GPUComputeMarketplace")
        credit = self.contract("AgentCreditProtocol")
        total_agents = int(credit.functions.totalAgents().call())
        total_liquidations = int(credit.functions.totalLiquidations().call())
        default_rate = (total_liquidations / total_agents) if total_agents else 0.0
        return {
            "chain_available": True,
            "totalMinted": _wei_string(cc.functions.totalMinted().call()),
            "totalBurned": _wei_string(cc.functions.totalBurned().call()),
            "totalSupply": _wei_string(cc.functions.totalSupply().call()),
            "totalSubsidyMinted": _wei_string(marketplace.functions.totalSubsidyMinted().call()),
            "totalAgents": total_agents,
            "totalLiquidations": total_liquidations,
            "totalDebt": _wei_string(credit.functions.totalDebt().call()),
            "default_rate": default_rate,
        }
