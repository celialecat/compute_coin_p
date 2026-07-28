from __future__ import annotations

from app.risk import WAD, CreditFeatures, score_credit


def test_collateral_improves_score_and_limit() -> None:
    poor = score_credit(
        CreditFeatures(
            prior_repayments=0,
            prior_defaults=0,
            requested_amount=100 * WAD,
            collateral=0,
            revenue_estimate=0,
            account_age=0,
        )
    )
    rich = score_credit(
        CreditFeatures(
            prior_repayments=0,
            prior_defaults=0,
            requested_amount=100 * WAD,
            collateral=1000 * WAD,
            revenue_estimate=0,
            account_age=0,
        )
    )
    assert rich.credit_score > poor.credit_score
    assert rich.recommended_credit_limit >= poor.recommended_credit_limit


def test_defaults_force_zero_limit() -> None:
    assessment = score_credit(
        CreditFeatures(
            prior_repayments=100 * WAD,
            prior_defaults=1,
            requested_amount=100 * WAD,
            collateral=1000 * WAD,
            revenue_estimate=1000 * WAD,
            account_age=365,
        )
    )
    assert assessment.approved is False
    assert assessment.recommended_credit_limit == 0
    assert assessment.risk_tier == "default"


def test_approval_thresholds() -> None:
    assessment = score_credit(
        CreditFeatures(
            prior_repayments=500 * WAD,
            prior_defaults=0,
            requested_amount=100 * WAD,
            collateral=1000 * WAD,
            revenue_estimate=2000 * WAD,
            account_age=365,
        )
    )
    assert assessment.approved is True
    assert assessment.recommended_credit_limit >= 100 * WAD
