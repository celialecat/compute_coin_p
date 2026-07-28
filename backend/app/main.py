from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .chain import ChainClient
from .config import Settings
from .risk import CreditAssessment, CreditFeatures, RiskStore


class ScoreRequest(CreditFeatures):
    pass


class CreditLineResponse(BaseModel):
    agent: str
    credit_score: int
    approved: bool
    recommended_credit_limit: int
    risk_tier: str
    on_chain: bool
    tx_hash: str | None = None


class OracleActionResponse(BaseModel):
    agent: str
    on_chain: bool
    tx_hash: str | None = None


settings = Settings.from_env()
chain_client = ChainClient(settings)
risk_store = RiskStore()
app = FastAPI(title="ComputeCoin Central Bank Risk & Oracle Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _assessment_to_dict(agent: str, assessment: CreditAssessment) -> dict[str, Any]:
    return {
        "agent": agent,
        "credit_score": assessment.credit_score,
        "approved": assessment.approved,
        "recommended_credit_limit": assessment.recommended_credit_limit,
        "risk_tier": assessment.risk_tier,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "chain_available": chain_client.chain_available,
        "deployment_loaded": chain_client.deployment is not None,
    }


@app.post("/agents/{address}/score")
def score_agent(address: str, body: ScoreRequest) -> dict[str, Any]:
    assessment = risk_store.update_profile(address, body)
    return _assessment_to_dict(address, assessment)


@app.post("/agents/{address}/credit-line", response_model=CreditLineResponse)
def credit_line(address: str, body: ScoreRequest) -> CreditLineResponse:
    assessment = risk_store.update_profile(address, body)
    tx_hash: str | None = None
    on_chain = False
    if assessment.approved and chain_client.chain_available:
        tx_hash = chain_client.set_credit_limit(address, assessment.recommended_credit_limit)
        on_chain = True
    return CreditLineResponse(
        agent=address,
        credit_score=assessment.credit_score,
        approved=assessment.approved,
        recommended_credit_limit=assessment.recommended_credit_limit,
        risk_tier=assessment.risk_tier,
        on_chain=on_chain,
        tx_hash=tx_hash,
    )


@app.get("/agents/{address}")
def agent_state(address: str) -> dict[str, Any]:
    state = chain_client.get_agent_state(address)
    state["agent"] = address
    state["chain_available"] = chain_client.chain_available
    return state


@app.post("/agents/{address}/liquidate", response_model=OracleActionResponse)
def liquidate_agent(address: str) -> OracleActionResponse:
    if not chain_client.chain_available:
        raise HTTPException(status_code=503, detail="chain unavailable")
    tx_hash = chain_client.liquidate(address)
    return OracleActionResponse(agent=address, on_chain=True, tx_hash=tx_hash)


@app.get("/macro")
def macro() -> dict[str, Any]:
    return chain_client.get_macro()
