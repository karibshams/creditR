"""Page 4: Cutoff & Profitability Simulator (UI only — logic in src/simulator.py)."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DEFAULT_FUNDING_COST_ANNUAL,
    DEFAULT_LGD,
    DEFAULT_OPERATING_COST_BDT,
    DEFAULT_PD_CUTOFF,
)
from src.simulator import (
    load_simulation_cohort,
    simulate_cutoff_curve,
    simulate_cutoff_economics,
)
from src.ui_theme import AMBER, CORAL, TEAL, apply_theme, kpi_card, render_disclaimer_banner, style_plotly

st.set_page_config(page_title="Simulator | SahajScore", page_icon="🎛️", layout="wide")
apply_theme()
render_disclaimer_banner()

st.title("🎛️ Credit Policy & Profitability Simulator")
st.caption("Simulate PD cutoff, Expected Loss (PD × LGD × EAD), funding cost, operating cost, recovery, and net profit on the out-of-time cohort.")

@st.cache_data(show_spinner="Loading simulation cohort...")
def _get_cohort():
    return load_simulation_cohort()

cohort = _get_cohort()

s1, s2, s3, s4 = st.columns(4)
with s1:
    pd_cutoff = st.slider("Approval PD Cutoff", 0.05, 0.40, float(DEFAULT_PD_CUTOFF), step=0.01)
with s2:
    recovery_rate = st.slider("Recovery Rate (%)", 10, 60, int(round((1.0 - DEFAULT_LGD) * 100)), step=5) / 100.0
    lgd = 1.0 - recovery_rate
with s3:
    funding_rate = st.slider("Annual Funding Cost (%)", 6.0, 16.0, float(DEFAULT_FUNDING_COST_ANNUAL * 100), step=0.5) / 100.0
with s4:
    op_cost = st.number_input("Operating Cost / Loan (BDT)", 200.0, 2000.0, float(DEFAULT_OPERATING_COST_BDT), step=50.0)

econ = simulate_cutoff_economics(
    cohort, pd_cutoff=pd_cutoff, lgd=lgd, funding_rate_annual=funding_rate, operating_cost_bdt=op_cost
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    kpi_card("Approval Rate", f"{econ['approval_rate_pct']:.1f}%", f"{econ['n_approved']:,} approved")
with k2:
    kpi_card("Expected Loss (EL)", f"৳{econ['expected_loss_bdt']/1e6:,.2f}M", f"LGD {int(lgd*100)}% | EAD ৳{econ['total_ead_bdt']/1e6:,.1f}M")
with k3:
    kpi_card("Recovery + Revenue", f"৳{(econ['interest_revenue_bdt']+econ['recovery_bdt'])/1e6:,.2f}M", f"Recovery ৳{econ['recovery_bdt']/1e6:,.2f}M")
with k4:
    kpi_card("Net Profit", f"৳{econ['net_profit_bdt']/1e6:,.2f}M", f"Realized Default: {econ['realized_default_rate_pct']:.2f}%")

curve_df = pd.DataFrame(simulate_cutoff_curve(cohort, lgd=lgd, funding_rate_annual=funding_rate, operating_cost_bdt=op_cost))

fig = go.Figure()
fig.add_trace(go.Scatter(x=curve_df["pd_cutoff"], y=curve_df["net_profit_bdt"], name="Net Profit (BDT)", line=dict(color=TEAL, width=3)))
fig.add_trace(go.Scatter(x=curve_df["pd_cutoff"], y=curve_df["expected_loss_bdt"], name="Expected Loss (BDT)", line=dict(color=CORAL, width=2, dash="dash")))
fig.add_vline(x=pd_cutoff, line_dash="dot", line_color=AMBER, annotation_text=f"Cutoff {pd_cutoff:.2f}")
fig.update_layout(title="Net Profit & Expected Loss vs PD Cutoff", xaxis_title="PD Cutoff", yaxis_title="BDT")
st.plotly_chart(style_plotly(fig, height=380), use_container_width=True)

with st.expander("Unit Economics Breakdown (BDT)"):
    st.json(econ)
