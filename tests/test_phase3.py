"""Tests for Phase 3: scoring, portfolio analytics, and Groq LLM fallback."""

import os

from src.llm_explainer import explain_decision, review_portfolio
from src.portfolio_analytics import (
    get_dpd_distribution,
    get_portfolio_kpis,
    get_retailer_risk_summary,
    get_vintage_default_rates,
)
from src.scoring import get_sample_applicants, score_applicant


def test_sample_applicants_scoring_order():
    samples = get_sample_applicants()
    assert len(samples) == 3
    pds = [score_applicant(s)["pd"] for s in samples]
    assert pds[0] < pds[1] < pds[2], f"Expected Low < Borderline < High PD, got {pds}"
    res_low = score_applicant(samples[0])
    assert res_low["decision"] in {"Approve", "Manual Review", "Reject"}
    assert len(res_low["shap_reasons"]) == 6


def test_portfolio_analytics_queries():
    kpis = get_portfolio_kpis()
    assert kpis["total_loans"] == 100000
    assert kpis["mature_loans"] > 50000
    assert 5.0 < kpis["mature_default_rate_pct"] < 20.0

    dpd = get_dpd_distribution()
    assert dpd["loan_count"].sum() == 100000

    vint = get_vintage_default_rates()
    assert len(vint) == 24

    tiers = get_retailer_risk_summary()
    assert set(tiers["retailer_tier"]) == {"Tier-A", "Tier-B", "Tier-C"}


def test_llm_explainer_fallback_without_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    samples = get_sample_applicants()
    res = score_applicant(samples[0])

    en = explain_decision(res, res["shap_reasons"], language="English")
    assert en["source"] == "fallback"
    assert res["decision"] in en["text"]

    bn = explain_decision(res, res["shap_reasons"], language="Bangla")
    assert bn["source"] == "fallback"
    assert "সিদ্ধান্ত" in bn["text"]

    port = review_portfolio({"total_loans": 100000, "mature_default_rate_pct": 11.5}, language="English")
    assert port["source"] == "fallback"
    assert "100,000" in port["text"]
