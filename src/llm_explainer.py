"""Groq LLM explanations (Bangla / English) with strict non-interference & fallback.

The LLM NEVER alters any credit score, PD, or Approve/Review/Reject decision.
Portfolio review receives ONLY aggregated statistics, never raw customer rows.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from groq import Groq

from src.config import GROQ_MODEL


def _call_groq(prompt: str, system_prompt: str, model: str = GROQ_MODEL) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured")
    client = Groq(api_key=api_key, timeout=15.0)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=450,
    )
    return (resp.choices[0].message.content or "").strip()


def _fallback_decision_explanation(
    decision_result: Dict[str, Any],
    shap_reasons: List[Dict[str, Any]],
    language: str,
) -> str:
    pd_pct = decision_result["pd"] * 100
    dec = decision_result["decision"]
    top_feats = ", ".join(
        f"{r['feature']} ({'+' if r['shap_impact'] > 0 else ''}{r['shap_impact']:.3f})"
        for r in shap_reasons[:3]
    )
    if language == "Bangla":
        return (
            f"সিদ্ধান্ত: {dec} (খেলাপি ঝুঁকি PD: {pd_pct:.1f}%)।\n"
            f"প্রধান প্রভাবকসমূহ: {top_feats}।\n"
            "দ্রষ্টব্য: Groq AI সেবা বর্তমানে অনুপলব্ধ থাকায় এটি স্বয়ংক্রিয় নিয়ম-ভিত্তিক সারসংক্ষেপ।"
        )
    return (
        f"Decision: {dec} (Estimated 6-month PD: {pd_pct:.1f}%).\n"
        f"Top SHAP drivers: {top_feats}.\n"
        "Note: Showing deterministic fallback summary (Groq API unavailable)."
    )


def _fallback_portfolio_review(stats: Dict[str, Any], language: str) -> str:
    if language == "Bangla":
        return (
            f"পোর্টফোলিও সারসংক্ষেপ: মোট ঋণ {stats.get('total_loans', 0):,}, "
            f"৬০+ DPD খেলাপি হার {stats.get('mature_default_rate_pct', 0):.2f}%। "
            "উচ্চ-ঝুঁকিপূর্ণ রিটেইলার ও কিস্তি-আয় অনুপাত বেশি এমন আবেদনগুলোতে ডাউন পেমেন্ট বাড়ানোর পরামর্শ দেওয়া হচ্ছে।"
        )
    return (
        f"Portfolio Summary: {stats.get('total_loans', 0):,} total loans, "
        f"mature 60+ DPD default rate {stats.get('mature_default_rate_pct', 0):.2f}%. "
        "Focus underwriting tightening on Tier-C retailers and high installment-to-income segments."
    )


def explain_decision(
    decision_result: Dict[str, Any],
    shap_reasons: List[Dict[str, Any]],
    language: str = "English",
    model: str = GROQ_MODEL,
) -> Dict[str, Any]:
    """Generate a clear Bangla or English explanation of an already-computed decision."""
    lang_instruction = (
        "Respond in natural, clear Bengali (Bangla script)."
        if language == "Bangla"
        else "Respond in clear, concise English."
    )
    system_prompt = (
        "You are a senior credit risk analyst explaining a smartphone-financing decision. "
        "You MUST NOT change or question the given PD or decision. Explain only why the "
        "model reached it based on the SHAP drivers, in 3-5 short bullet points."
    )
    payload = {
        "decision": decision_result["decision"],
        "pd_percent": round(decision_result["pd"] * 100, 2),
        "recommended_down_payment_pct": decision_result.get("recommended_down_payment_pct"),
        "recommended_tenor_months": decision_result.get("recommended_tenor_months"),
        "top_shap_drivers": shap_reasons[:5],
    }
    prompt = f"{lang_instruction}\n\nExplain this credit decision:\n{json.dumps(payload, default=str)}"

    try:
        text = _call_groq(prompt, system_prompt=system_prompt, model=model)
        if text:
            return {"text": text, "source": "groq", "model": model}
    except Exception:
        pass

    return {
        "text": _fallback_decision_explanation(decision_result, shap_reasons, language),
        "source": "fallback",
        "model": "deterministic",
    }


def review_portfolio(
    aggregated_stats: Dict[str, Any],
    language: str = "English",
    model: str = GROQ_MODEL,
) -> Dict[str, Any]:
    """Generate executive portfolio risk feedback from AGGREGATED stats only."""
    lang_instruction = (
        "Respond in natural, clear Bengali (Bangla script)."
        if language == "Bangla"
        else "Respond in clear, concise English."
    )
    system_prompt = (
        "You are a Chief Risk Officer reviewing aggregated portfolio KPIs for a synthetic "
        "Bangladesh smartphone-financing portfolio. Provide 3-4 actionable risk observations. "
        "Never invent numbers not present in the input."
    )
    prompt = f"{lang_instruction}\n\nAggregated portfolio metrics:\n{json.dumps(aggregated_stats, default=str)}"

    try:
        text = _call_groq(prompt, system_prompt=system_prompt, model=model)
        if text:
            return {"text": text, "source": "groq", "model": model}
    except Exception:
        pass

    return {
        "text": _fallback_portfolio_review(aggregated_stats, language),
        "source": "fallback",
        "model": "deterministic",
    }
