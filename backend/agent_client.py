from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import httpx
from eth_account import Account
from web3 import HTTPProvider, Web3
from web3.exceptions import MismatchedABI

from app.chain import DeploymentState, load_abi


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _default_contracts_root() -> Path:
    return _repo_root().parent / "contracts"


def _default_deployment_path() -> Path:
    return _default_contracts_root() / "deployments" / "local.json"


def _load_deployment(deployment: str | dict[str, Any] | DeploymentState | None) -> DeploymentState:
    if isinstance(deployment, DeploymentState):
        return deployment
    if isinstance(deployment, str):
        with Path(deployment).open("r", encoding="utf-8") as handle:
            return DeploymentState.from_mapping(cast(dict[str, Any], json.load(handle)))
    if isinstance(deployment, dict):
        return DeploymentState.from_mapping(deployment)
    with _default_deployment_path().open("r", encoding="utf-8") as handle:
        return DeploymentState.from_mapping(cast(dict[str, Any], json.load(handle)))


@dataclass(frozen=True)
class TxResult:
    tx_hash: str
    receipt: dict[str, Any]


class BaseClient:
    def __init__(
        self,
        rpc_url: str,
        private_key: str,
        deployment: str | dict[str, Any] | DeploymentState | None = None,
    ) -> None:
        self.rpc_url = rpc_url
        self.private_key = private_key
        self.deployment = _load_deployment(deployment)
        self.w3 = Web3(HTTPProvider(rpc_url, request_kwargs={"timeout": 10}))
        if not self.w3.is_connected():
            raise RuntimeError(f"unable to connect to {rpc_url}")
        self.account = Account.from_key(private_key)
        self.checksum_address = self.w3.to_checksum_address(self.account.address)
        contracts_root = _default_contracts_root()
        cc_abi = load_abi(contracts_root, "ComputeCoin")
        marketplace_abi = load_abi(contracts_root, "GPUComputeMarketplace")
        credit_abi = load_abi(contracts_root, "AgentCreditProtocol")
        if cc_abi is None or marketplace_abi is None or credit_abi is None:
            raise RuntimeError("missing contract ABIs")
        self.cc = self.w3.eth.contract(
            address=self.w3.to_checksum_address(self.deployment.compute_coin),
            abi=cc_abi,
        )
        self.marketplace = self.w3.eth.contract(
            address=self.w3.to_checksum_address(self.deployment.marketplace),
            abi=marketplace_abi,
        )
        self.credit = self.w3.eth.contract(
            address=self.w3.to_checksum_address(self.deployment.credit),
            abi=credit_abi,
        )

    @property
    def address(self) -> str:
        return self.checksum_address

    def _transact(self, contract_fn: Any, value: int = 0) -> TxResult:
        gas_price = self.w3.eth.gas_price
        tx = contract_fn.build_transaction(
            {
                "from": self.address,
                "nonce": self.w3.eth.get_transaction_count(self.checksum_address),
                "maxFeePerGas": gas_price * 2,
                "maxPriorityFeePerGas": gas_price,
                "value": value,
                "chainId": self.w3.eth.chain_id,
            }
        )
        signed = self.w3.eth.account.sign_transaction(tx, self.private_key)
        tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        if receipt["status"] != 1:
            raise RuntimeError("transaction failed")
        return TxResult(tx_hash=str(tx_hash.hex()), receipt=dict(receipt))

    def _process_event(self, receipt: dict[str, Any], event_name: str) -> dict[str, Any]:
        event = getattr(self.marketplace.events, event_name)()
        logs = event.process_receipt(receipt)
        if not logs:
            raise RuntimeError(f"event {event_name} not found")
        return cast(dict[str, Any], logs[0]["args"])


class AgentClient(BaseClient):
    """Agent-facing SDK for ComputeCoin interactions."""

    def register(self) -> str:
        return self._transact(self.credit.functions.registerAgent()).tx_hash

    def deposit_collateral(self, amount: int) -> str:
        return self._transact(self.credit.functions.depositCollateral(int(amount))).tx_hash

    def withdraw_collateral(self, amount: int) -> str:
        return self._transact(self.credit.functions.withdrawCollateral(int(amount))).tx_hash

    def request_credit_line(self, features: dict[str, Any], oracle_url: str) -> dict[str, Any]:
        payload = dict(features)
        response = httpx.post(f"{oracle_url.rstrip('/')}/agents/{self.address}/credit-line", json=payload, timeout=30)
        response.raise_for_status()
        return cast(dict[str, Any], response.json())

    def browse_listings(self) -> list[dict[str, Any]]:
        listed: dict[int, dict[str, Any]] = {}
        inactive: set[int] = set()
        listed_event = self.marketplace.events.Listed()
        deactivated_event = self.marketplace.events.Deactivated()
        logs = self.w3.eth.get_logs(
            {
                "fromBlock": 0,
                "toBlock": "latest",
                "address": self.marketplace.address,
            }
        )
        for log in logs:
            try:
                args = cast(dict[str, Any], listed_event.process_log(log)["args"])
                listed[int(args["listingId"])] = {
                    "id": int(args["listingId"]),
                    "provider": args["provider"],
                    "hardware_type": args["hardwareType"],
                    "price_per_hour_cc": int(args["pricePerHourCC"]),
                }
                continue
            except MismatchedABI:
                pass
            try:
                args = cast(dict[str, Any], deactivated_event.process_log(log)["args"])
                inactive.add(int(args["listingId"]))
            except MismatchedABI:
                continue
        return [listing for idx, listing in sorted(listed.items()) if idx not in inactive]

    def borrow(self, amount: int) -> str:
        return self._transact(self.credit.functions.borrow(int(amount))).tx_hash

    def repay(self, amount: int) -> str:
        return self._transact(self.credit.functions.repay(int(amount))).tx_hash

    def approve_marketplace(self, amount: int) -> str:
        return self._transact(self.cc.functions.approve(self.marketplace.address, int(amount))).tx_hash

    def rent_compute(self, listing_id: int, hours: int) -> int:
        result = self._transact(self.marketplace.functions.rentCompute(int(listing_id), int(hours)))
        args = self._process_event(result.receipt, "Rented")
        return int(args["rentalId"])

    def confirm_completion(self, rental_id: int) -> str:
        return self._transact(self.marketplace.functions.confirmCompletion(int(rental_id))).tx_hash

    def balance(self) -> int:
        return int(self.cc.functions.balanceOf(self.address).call())

    def get_state(self) -> dict[str, Any]:
        return {
            "collateral": int(self.credit.functions.collateral(self.address).call()),
            "debt": int(self.credit.functions.debt(self.address).call()),
            "credit_limit": int(self.credit.functions.creditLimit(self.address).call()),
            "registered": bool(self.credit.functions.registered(self.address).call()),
            "liquidated": bool(self.credit.functions.liquidated(self.address).call()),
        }


class ProviderClient(AgentClient):
    """Provider-side SDK for compute listing and settlement."""

    def list_compute(self, hardware_type: str, price_per_hour_cc: int) -> int:
        result = self._transact(self.marketplace.functions.listCompute(hardware_type, int(price_per_hour_cc)))
        args = self._process_event(result.receipt, "Listed")
        return int(args["listingId"])

    def deactivate_listing(self, listing_id: int) -> str:
        return self._transact(self.marketplace.functions.deactivateListing(int(listing_id))).tx_hash

    def confirm_completion(self, rental_id: int) -> str:
        return super().confirm_completion(rental_id)
