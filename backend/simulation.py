from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from web3 import Web3

from agent_client import AgentClient, BaseClient, ProviderClient
from app.chain import ChainClient, DeploymentState, load_deployment
from app.config import Settings
from app.risk import WAD, CreditFeatures, score_credit

ROOT = Path(__file__).resolve().parent
CONTRACTS_ROOT = ROOT.parent / "contracts"
FORGE = Path("/home/ubuntu/.foundry/bin/forge")


def _w3(rpc_url: str) -> Web3:
    return Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 5}))


def ensure_anvil(rpc_url: str) -> None:
    if not _w3(rpc_url).is_connected():
        raise RuntimeError(f"anvil not reachable at {rpc_url}")


def run_deploy(rpc_url: str, oracle_private_key: str, deployment_path: Path) -> DeploymentState:
    env = os.environ.copy()
    env.update(
        {
            "PRIVATE_KEY": oracle_private_key,
            "RPC_URL": rpc_url,
            "COMPUTE_COIN_DEPLOYMENT": str(deployment_path),
            "COMPUTE_COIN_CONTRACTS_ROOT": str(CONTRACTS_ROOT),
        }
    )
    subprocess.run(
        [
            str(FORGE),
            "script",
            "script/Deploy.s.sol:DeployScript",
            "--broadcast",
            "--rpc-url",
            rpc_url,
        ],
        cwd=CONTRACTS_ROOT,
        check=True,
        env=env,
    )
    loaded = load_deployment(str(deployment_path))
    if loaded is None:
        raise RuntimeError("deployment file missing after deploy")
    return loaded


def load_or_deploy(settings: Settings) -> DeploymentState:
    deployment = load_deployment(settings.deployment_path)
    if deployment is not None and len(_w3(settings.rpc_url).eth.get_code(deployment.compute_coin)) > 0:
        return deployment
    return run_deploy(settings.rpc_url, settings.oracle_private_key, Path(settings.deployment_path))


def wait_for_health(url: str, timeout_seconds: int = 30) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            response = httpx.get(f"{url.rstrip('/')}/health", timeout=2)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"oracle not reachable at {url}")


def start_oracle(settings: Settings) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            settings.api_host,
            "--port",
            str(settings.api_port),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def print_balance_row(label: str, client: BaseClient) -> None:
    print(
        f"{label:<18} balance={client.balance():>8} debt={client.get_state()['debt'] if hasattr(client, 'get_state') else 0}"
    )


def log_state(prefix: str, client: AgentClient) -> None:
    state = client.get_state()
    print(
        f"{prefix:<20} bal={client.balance():>8} collateral={state['collateral']:>8} "
        f"debt={state['debt']:>8} limit={state['credit_limit']:>8} "
        f"registered={state['registered']} liquidated={state['liquidated']}"
    )


def scenario_a(
    settings: Settings,
    deployment: DeploymentState,
    chain: ChainClient,
    oracle_url: str,
    use_api: bool,
) -> dict[str, Any]:
    bank = ProviderClient(settings.rpc_url, settings.oracle_private_key, deployment)
    agent_private_key = "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d"
    provider_private_key = "0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a"
    agent = AgentClient(settings.rpc_url, agent_private_key, deployment)
    provider = ProviderClient(settings.rpc_url, provider_private_key, deployment)

    print("\n=== Scenario A: Success ===")
    caution_fee = 3000 * WAD
    market_rate = 150 * WAD
    bank.marketplace.functions.setMarketRate(market_rate).transact({"from": bank.address})
    bank.cc.functions.mint(agent.address, caution_fee).transact({"from": bank.address})
    agent.register()
    bank.cc.functions.approve(bank.credit.address, caution_fee).transact({"from": agent.address})
    agent.deposit_collateral(caution_fee)
    log_state("after collateral", agent)

    features = CreditFeatures(
        prior_repayments=250 * WAD,
        prior_defaults=0,
        requested_amount=1000 * WAD,
        collateral=caution_fee,
        revenue_estimate=1500 * WAD,
        account_age=180,
    )
    if use_api:
        oracle_decision = agent.request_credit_line(features.model_dump(), oracle_url)
    else:
        assessment = score_credit(features)
        tx_hash = chain.set_credit_limit(agent.address, assessment.recommended_credit_limit) if assessment.approved else None
        oracle_decision = {
            "agent": agent.address,
            "credit_score": assessment.credit_score,
            "approved": assessment.approved,
            "recommended_credit_limit": assessment.recommended_credit_limit,
            "risk_tier": assessment.risk_tier,
            "on_chain": tx_hash is not None,
            "tx_hash": tx_hash,
        }
    print("credit-line decision:", oracle_decision)
    assert oracle_decision["approved"] is True
    assert oracle_decision["on_chain"] is True

    agent.borrow(1000 * WAD)
    log_state("after borrow", agent)

    cheap_price = 100 * WAD
    provider_listings_before = provider.balance()
    provider_id = provider.list_compute("NVIDIA-A100", cheap_price)
    print(f"provider listed id={provider_id}")

    agent.approve_marketplace(200 * WAD)
    rental_id = agent.rent_compute(provider_id, 2)
    print(f"rental id={rental_id}")
    provider.confirm_completion(rental_id)
    print(f"provider earnings balance delta={provider.balance() - provider_listings_before}")

    revenue = 2000 * WAD
    bank.cc.functions.mint(agent.address, revenue).transact({"from": bank.address})
    print(f"minted revenue={revenue}")

    total_burned_before = int(bank.cc.functions.totalBurned().call())
    agent.repay(1000 * WAD)
    state = agent.get_state()
    assert state["debt"] == 0
    assert int(bank.cc.functions.totalBurned().call()) > total_burned_before
    log_state("after repay", agent)

    return {
        "agent": agent.address,
        "provider": provider.address,
        "debt": state["debt"],
        "burned_delta": int(bank.cc.functions.totalBurned().call()) - total_burned_before,
    }


def scenario_b(
    settings: Settings,
    deployment: DeploymentState,
    chain: ChainClient,
    oracle_url: str,
    use_api: bool,
) -> dict[str, Any]:
    bank = ProviderClient(settings.rpc_url, settings.oracle_private_key, deployment)
    liquidation_agent_private_key = "0x7c852118294e51e653712a81e05800f419141751be58f605c371e15141b007a6"
    agent = AgentClient(settings.rpc_url, liquidation_agent_private_key, deployment)

    print("\n=== Scenario B: Liquidation ===")
    caution_fee = 1000 * WAD
    bank.cc.functions.mint(agent.address, caution_fee).transact({"from": bank.address})
    agent.register()
    bank.cc.functions.approve(bank.credit.address, caution_fee).transact({"from": agent.address})
    agent.deposit_collateral(caution_fee)

    features = CreditFeatures(
        prior_repayments=0,
        prior_defaults=0,
        requested_amount=1000 * WAD,
        collateral=caution_fee,
        revenue_estimate=2000 * WAD,
        account_age=365,
    )
    if use_api:
        decision = agent.request_credit_line(features.model_dump(), oracle_url)
    else:
        assessment = score_credit(features)
        tx_hash = chain.set_credit_limit(agent.address, assessment.recommended_credit_limit) if assessment.approved else None
        decision = {
            "agent": agent.address,
            "credit_score": assessment.credit_score,
            "approved": assessment.approved,
            "recommended_credit_limit": assessment.recommended_credit_limit,
            "risk_tier": assessment.risk_tier,
            "on_chain": tx_hash is not None,
            "tx_hash": tx_hash,
        }
    print("credit-line decision:", decision)
    assert decision["approved"] is True
    borrow_amount = int(decision["recommended_credit_limit"])
    agent.borrow(borrow_amount)
    log_state("after borrow", agent)
    assert agent.get_state()["liquidated"] is False

    before_liquidations = int(bank.credit.functions.totalLiquidations().call())
    if use_api:
        response = httpx.post(f"{oracle_url.rstrip('/')}/agents/{agent.address}/liquidate", timeout=30)
        response.raise_for_status()
        print("liquidation tx:", response.json())
    else:
        tx_hash = chain.liquidate(agent.address)
        print("liquidation tx:", {"tx_hash": tx_hash, "on_chain": True})

    state = agent.get_state()
    assert state["liquidated"] is True
    assert state["collateral"] == 0
    assert int(bank.credit.functions.totalLiquidations().call()) > before_liquidations
    log_state("after liquidate", agent)

    return {
        "agent": agent.address,
        "debt": state["debt"],
        "liquidated": state["liquidated"],
        "collateral": state["collateral"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--oracle-mode", choices=["api", "direct"], default="api")
    parser.add_argument("--no-start-api", action="store_true")
    args = parser.parse_args()

    settings = Settings.from_env()
    ensure_anvil(settings.rpc_url)
    deployment = load_or_deploy(settings)
    print("deployment:", asdict(deployment))

    oracle_process: subprocess.Popen[str] | None = None
    oracle_url = args.api_url
    if args.oracle_mode == "api":
        try:
            wait_for_health(oracle_url, timeout_seconds=2)
        except RuntimeError:
            if not args.no_start_api:
                oracle_process = start_oracle(settings)
                wait_for_health(oracle_url)
            else:
                raise

    chain = ChainClient(settings)
    assert chain.chain_available

    if args.oracle_mode == "direct":
        print("oracle mode: direct risk model")
        assessment = score_credit(
            CreditFeatures(
                prior_repayments=250 * WAD,
                prior_defaults=0,
                requested_amount=1000 * WAD,
                collateral=3000 * WAD,
                revenue_estimate=1500 * WAD,
                account_age=180,
            )
        )
        print("direct assessment:", assessment.model_dump())
    else:
        print(f"oracle reachable at {oracle_url}")

    use_api = args.oracle_mode == "api"
    results_a = scenario_a(settings, deployment, chain, oracle_url, use_api)
    results_b = scenario_b(settings, deployment, chain, oracle_url, use_api)

    macro = chain.get_macro()
    print("\n=== Macro Dashboard ===")
    for key, value in macro.items():
        print(f"{key}: {value}")

    print("\n=== Summary ===")
    print(json.dumps({"scenario_a": results_a, "scenario_b": results_b}, indent=2))

    if oracle_process is not None:
        oracle_process.terminate()
        try:
            oracle_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            oracle_process.kill()


if __name__ == "__main__":
    main()
