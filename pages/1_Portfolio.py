"""Page 1: Portfolio Overview (UI only — logic in src/portfolio_analytics.py)."""

import plotly.express as px
import streamlit as st

from src.llm_explainer import review_portfolio
from src.portfolio_analytics import (
    get_dpd_distribution,
    get_portfolio_kpis,
    get_retailer_risk_summary,
    get_top_risky_retailers,
    get_vintage_default_rates,
)
from src.ui_theme import TEAL, apply_theme, kpi_card, render_disclaimer_banner, style_plotly

st.set_page_config(page_title="Portfolio | SahajScore", page_icon="📊", layout="wide")
apply_theme()
render_disclaimer_banner()

st.title("📊 Portfolio Risk Overview")

kpis = get_portfolio_kpis()
c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Total Loans", f"{kpis['total_loans']:,}", f"Avg Down: {kpis['avg_down_payment_pct']}%")
with c2:
    kpi_card("Total Principal", f"৳{kpis['total_principal_bdt']/1e6:,.1f}M", f"Avg Phone: ৳{kpis['avg_phone_price_bdt']:,.0f}")
with c3:
    kpi_card("Mature Loans (6M+)", f"{kpis['mature_loans']:,}", "Labelled 60+ DPD")
with c4:
    kpi_card("60+ DPD Default Rate", f"{kpis['mature_default_rate_pct']:.2f}%", "Mature vintages")

col_left, col_right = st.columns(2)

with col_left:
    dpd_df = get_dpd_distribution()
    fig_dpd = px.bar(
        dpd_df,
        x="dpd_bucket",
        y="loan_count",
        title="Current DPD Bucket Distribution",
        color="dpd_bucket",
        color_discrete_sequence=[TEAL, "#38BDF8", "#F59E0B", "#F43F5E"],
    )
    st.plotly_chart(style_plotly(fig_dpd), use_container_width=True)

with col_right:
    vint_df = get_vintage_default_rates()
    mature_vint = vint_df.dropna(subset=["default_rate_pct"])
    fig_vint = px.line(
        mature_vint,
        x="vintage_month",
        y="default_rate_pct",
        markers=True,
        title="Mature Vintage 60+ DPD Default Rate (%)",
        color_discrete_sequence=[TEAL],
    )
    fig_vint.update_yaxes(title="Default Rate (%)")
    st.plotly_chart(style_plotly(fig_vint), use_container_width=True)

st.subheader("Retailer Channel Risk")
r1, r2 = st.columns([1, 1.3])
tier_df = get_retailer_risk_summary()
with r1:
    fig_tier = px.bar(
        tier_df,
        x="retailer_tier",
        y="default_rate_pct",
        text="default_rate_pct",
        title="60+ DPD Default Rate by Retailer Tier (%)",
        color="retailer_tier",
        color_discrete_sequence=[TEAL, "#F59E0B", "#F43F5E"],
    )
    st.plotly_chart(style_plotly(fig_tier, height=340), use_container_width=True)

with r2:
    st.markdown("**Top Risky Retailers (min 50 mature loans)**")
    risky_ret = get_top_risky_retailers(limit=12)
    st.dataframe(risky_ret, use_container_width=True, hide_index=True)

st.divider()
st.subheader("🤖 AI Portfolio Review (Aggregated Stats Only)")
lang = st.radio("Explanation Language", ["English", "Bangla"], horizontal=True, key="port_lang")
if st.button("AI Portfolio Review", type="primary"):
    aggregated_stats = {
        **kpis,
        "dpd_distribution": dpd_df.to_dict(orient="records"),
        "retailer_tiers": tier_df.to_dict(orient="records"),
        "recent_vintage_default_pct": mature_vint.tail(3).to_dict(orient="records"),
    }
    with st.spinner("Generating executive risk review..."):
        res = review_portfolio(aggregated_stats, language=lang)
    st.info(res["text"])
    st.caption(f"Source: {res['source']} ({res['model']}) — Aggregated metrics only; no raw rows sent.")
