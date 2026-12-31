"""Page 5: Model Monitoring, Fairness & Incremental Update (UI only)."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.monitoring import compute_monitoring_drift, load_registry
from src.ui_theme import AMBER, CORAL, TEAL, apply_theme, kpi_card, render_disclaimer_banner, style_plotly
from src.updater import list_incoming_files, run_incremental_update

st.set_page_config(page_title="Monitoring | SahajScore", page_icon="🛰️", layout="wide")
apply_theme()
render_disclaimer_banner()

st.title("🛰️ Model Monitoring, Fairness & Updates")

registry = load_registry()
drift = compute_monitoring_drift()

lgbm_m = registry["application_models"]["lightgbm"]
lr_m = registry["application_models"]["logistic_regression"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Active Model", registry["active_version"], "LightGBM Production")
with c2:
    kpi_card("OOT ROC-AUC", f"{lgbm_m['roc_auc']:.4f}", f"LR: {lr_m['roc_auc']:.4f}")
with c3:
    kpi_card("OOT KS / PR-AUC", f"{lgbm_m['ks']:.4f}", f"PR-AUC: {lgbm_m['pr_auc']:.4f}")
with c4:
    psi_status = "Stable (<0.10)" if drift["pd_psi"] < 0.10 else ("Moderate (0.10-0.25)" if drift["pd_psi"] < 0.25 else "Alert (>=0.25)")
    kpi_card("PD Score PSI", f"{drift['pd_psi']:.4f}", psi_status)

col_l, col_r = st.columns(2)
with col_l:
    comp_df = pd.DataFrame([
        {"Model": "Logistic Regression", **lr_m},
        {"Model": "LightGBM", **lgbm_m},
    ])
    fig_m = px.bar(
        comp_df.melt(id_vars="Model", value_vars=["roc_auc", "pr_auc", "ks"]),
        x="variable",
        y="value",
        color="Model",
        barmode="group",
        title="Out-of-Time Model Comparison (ROC-AUC, PR-AUC, KS)",
        color_discrete_sequence=["#38BDF8", TEAL],
    )
    st.plotly_chart(style_plotly(fig_m, height=340), use_container_width=True)

with col_r:
    cal_df = pd.DataFrame(registry["calibration_bins"])
    fig_cal = go.Figure()
    fig_cal.add_trace(go.Scatter(x=cal_df["mean_pred"], y=cal_df["observed_rate"], mode="lines+markers", name="LightGBM", line=dict(color=TEAL, width=3)))
    fig_cal.add_trace(go.Scatter(x=[0, 0.4], y=[0, 0.4], mode="lines", name="Perfect Calibration", line=dict(color=AMBER, dash="dash")))
    fig_cal.update_layout(title="Probability Calibration Curve", xaxis_title="Mean Predicted PD", yaxis_title="Observed Default Rate")
    st.plotly_chart(style_plotly(fig_cal, height=340), use_container_width=True)

st.subheader("Feature Drift (PSI: Baseline Train vs Recent Cohort)")
f_psi_df = pd.DataFrame([{"feature": k, "psi": v} for k, v in drift["feature_psi"].items()])
st.dataframe(f_psi_df, use_container_width=True, hide_index=True)

st.subheader("Fairness Audit (Gender Excluded from ML Features)")
f1, f2 = st.columns(2)
with f1:
    st.markdown("**By Gender**")
    st.dataframe(pd.DataFrame(registry["fairness"]["by_gender"]), use_container_width=True, hide_index=True)
with f2:
    st.markdown("**By District**")
    dist_df = pd.DataFrame(registry["fairness"]["by_district"])
    fig_fair = px.bar(
        dist_df,
        x="group",
        y=["approval_rate", "actual_default_rate"],
        barmode="group",
        title="Approval Rate vs Actual Default Rate by District",
        color_discrete_sequence=[TEAL, CORAL],
    )
    st.plotly_chart(style_plotly(fig_fair, height=320), use_container_width=True)

st.divider()
st.subheader("🔄 Incremental Model Update (`data/incoming/`)")
incoming_files = list_incoming_files()
st.write(f"Files detected in `data/incoming/`: **{len(incoming_files)}**")
if incoming_files:
    st.write([f.name for f in incoming_files])

if st.button("Update", type="primary"):
    with st.spinner("Validating incoming data, retraining, and checking OOT ROC-AUC..."):
        upd_res = run_incremental_update()
    if upd_res["status"] == "no_files":
        st.warning(upd_res["message"])
    elif upd_res["promoted"]:
        st.success(f"Model promoted to {upd_res['version']} (AUC {upd_res['previous_auc']:.4f} -> {upd_res['candidate_auc']:.4f}).")
    else:
        st.info(f"Existing model kept (Candidate AUC {upd_res['candidate_auc']:.4f} <= Current {upd_res['previous_auc']:.4f}). Logged as {upd_res['version']}.")

st.markdown("**Model Version History**")
st.dataframe(pd.DataFrame(registry.get("history", [])), use_container_width=True, hide_index=True)
