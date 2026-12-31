"""SahajScore — Smartphone-Financing Credit Risk Demo (Streamlit Entrypoint)."""

import streamlit as st

from src.ui_theme import apply_theme, kpi_card, render_disclaimer_banner
from src.portfolio_analytics import get_portfolio_kpis

st.set_page_config(
    page_title="SahajScore | Credit Risk Demo",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()
render_disclaimer_banner()

st.title("📱 SahajScore — Smartphone-Financing Credit Risk")
st.caption(
    "Independent portfolio demo for alternative-data underwriting, early warning, "
    "profitability simulation, and model monitoring."
)

kpis = get_portfolio_kpis()
c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Total Synthetic Loans", f"{kpis['total_loans']:,}", "24-month book")
with c2:
    kpi_card("Financed Principal", f"৳{kpis['total_principal_bdt']/1e6:,.1f}M", f"Avg phone ৳{kpis['avg_phone_price_bdt']:,.0f}")
with c3:
    kpi_card("Mature Loans (6M+)", f"{kpis['mature_loans']:,}", "Immature excluded from target")
with c4:
    kpi_card("60+ DPD Default Rate", f"{kpis['mature_default_rate_pct']:.2f}%", "Mature cohort")

st.markdown("### Navigate Pages")
st.markdown(
    """
- **1 Portfolio**: DPD buckets, vintage default curves, retailer risk, and **AI Portfolio Review**.
- **2 Applicant**: Sample-customer buttons + underwriting form, PD score, Approve/Review/Reject, offer terms, SHAP reasons, and Bangla/English Groq explanation.
- **3 Early Warning**: Active loans under 30 DPD ranked by 30-day delinquency risk.
- **4 Simulator**: Cutoff slider, Expected Loss (`PD × LGD × EAD`), funding & operating cost, recovery, and net profit.
- **5 Monitoring**: PSI drift, ROC-AUC/PR-AUC/KS, calibration, fairness by district & gender, and incremental model update.
"""
)
