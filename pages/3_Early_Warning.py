"""Page 3: Early Warning Watchlist (UI only — logic in src/early_warning.py)."""

import plotly.express as px
import streamlit as st

from src.early_warning import get_early_warning_watchlist
from src.ui_theme import CORAL, TEAL, apply_theme, kpi_card, render_disclaimer_banner, style_plotly

st.set_page_config(page_title="Early Warning | SahajScore", page_icon="⚠️", layout="wide")
apply_theme()
render_disclaimer_banner()

st.title("⚠️ Early Warning — 30-Day Delinquency Risk")
st.caption("Active loans currently under 30 DPD, scored for probability of reaching 30+ DPD in the next 30 days.")

threshold = st.slider("High-Risk Alert Threshold (30-Day PD)", 0.10, 0.80, 0.25, step=0.05)

watchlist, summary = get_early_warning_watchlist(risk_threshold=threshold, limit=250)

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Active Loans (<30 DPD)", f"{summary['total_active_under_30dpd']:,}", "Monitored book")
with c2:
    kpi_card("Flagged High-Risk", f"{summary['flagged_high_risk']:,}", f"{summary['flagged_pct']:.2f}% of monitored")
with c3:
    kpi_card("Exposed Principal", f"৳{summary['exposed_principal_bdt']/1e6:,.2f}M", "At-risk EAD")
with c4:
    kpi_card("Alert Threshold", f"{int(threshold*100)}%", "30-day slip risk")

if not watchlist.empty:
    dist_counts = watchlist.groupby("district", as_index=False)["loan_id"].count().rename(columns={"loan_id": "flagged_loans"})
    fig = px.bar(
        dist_counts.sort_values("flagged_loans", ascending=False),
        x="district",
        y="flagged_loans",
        title="Flagged Early-Warning Loans by District",
        color_discrete_sequence=[CORAL],
    )
    st.plotly_chart(style_plotly(fig, height=300), use_container_width=True)

    st.subheader("Top Risky Customers Watchlist")
    districts = ["All"] + sorted(watchlist["district"].unique().tolist())
    sel_dist = st.selectbox("Filter by District", districts)
    view = watchlist if sel_dist == "All" else watchlist[watchlist["district"] == sel_dist]
    st.dataframe(view, use_container_width=True, hide_index=True)
else:
    st.success("No active loans exceed the selected early-warning threshold.")
