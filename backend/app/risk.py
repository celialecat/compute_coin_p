from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from pydantic import BaseModel, Field

WAD: Final[int] = 10**18


class CreditFeatures(BaseModel):
    prior_repayments: int = Field(default=0, ge=0)
    prior_defaults: int = Field(default=0, ge=0)
    requested_amount: int = Field(default=0, ge=0)
    collateral: int = Field(default=0, ge=0)
    revenue_estimate: int = Field(default=0, ge=0)
    account_age: int = Field(default=0, ge=0)


class CreditAssessment(BaseModel):
    credit_score: int
    approved: bool
    recommended_credit_limit: int
    risk_tier: str


class AgentProfile(BaseModel):
    address: str
    features: CreditFeatures
    assessment: CreditAssessment


def _clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(upper, value))


def _tier_for_score(score: int, defaults: int) -> str:
    if defaults > 0:
        return "default"
    if score >= 760:
        return "prime"
    if score >= 680:
        return "good"
    if score >= 600:
        return "watch"
    return "high_risk"


def score_credit(features: CreditFeatures) -> CreditAssessment:
    score = 540
    score += min(120, (features.collateral // (10 * WAD)) * 5)
    score += min(90, (features.prior_repayments // (5 * WAD)) * 4)
    score += min(70, (features.revenue_estimate // (20 * WAD)) * 3)
    score += min(40, (features.account_age // 30) * 2)
    score -= min(240, features.prior_defaults * 120)
    score -= min(80, features.requested_amount // (50 * WAD))
    if features.prior_defaults > 0:
        recommended_credit_limit = 0
    else:
        base_limit = (features.collateral * 3) // 2
        base_limit += features.revenue_estimate * 2
        base_limit += min(250 * WAD, features.prior_repayments)
        base_limit += (features.account_age * WAD) // 7
        base_limit -= min(base_limit, (features.requested_amount // 4))
        recommended_credit_limit = max(0, base_limit)
    score = _clamp(score, 300, 850)
    approved = features.prior_defaults == 0 and score >= 620 and recommended_credit_limit >= features.requested_amount
    if not approved:
        recommended_credit_limit = 0
    return CreditAssessment(
        credit_score=score,
        approved=approved,
        recommended_credit_limit=recommended_credit_limit,
        risk_tier=_tier_for_score(score, features.prior_defaults),
    )


@dataclass
class RiskStore:
    profiles: dict[str, AgentProfile] = field(default_factory=dict)

    def update_profile(self, address: str, features: CreditFeatures) -> CreditAssessment:
        assessment = score_credit(features)
        self.profiles[address.lower()] = AgentProfile(
            address=address.lower(),
            features=features,
            assessment=assessment,
        )
        return assessment

    def get_profile(self, address: str) -> AgentProfile | None:
        return self.profiles.get(address.lower())
