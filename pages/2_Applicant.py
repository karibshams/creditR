"""Page 2: Applicant Scoring & Explainability (UI only — logic in src/scoring.py & src/llm_explainer.py)."""

import plotly.express as px
import streamlit as st

from src.data_gen import DISTRICTS, OCCUPATIONS, PHONE_BRANDS
from src.llm_explainer import explain_decision
from src.scoring import get_sample_applicants, score_applicant
from src.ui_theme import CORAL, TEAL, apply_theme, kpi_card, render_disclaimer_banner, style_plotly

st.set_page_config(page_title="Applicant | SahajScore", page_icon="🪪", layout="wide")
apply_theme()
render_disclaimer_banner()

st.title("🪪 Applicant Credit Underwriting")

samples = get_sample_applicants()
if "applicant_form" not in st.session_state:
    st.session_state["applicant_form"] = samples[0].copy()

st.markdown("**Load Sample Synthetic Applicant:**")
b1, b2, b3 = st.columns(3)
for col, sample in zip([b1, b2, b3], samples):
    with col:
        if st.button(sample["label"], use_container_width=True):
            st.session_state["applicant_form"] = sample.copy()

cur = st.session_state["applicant_form"]

with st.form("applicant_scoring_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Age", 19, 60, int(cur["age"]))
        district = st.selectbox("District", DISTRICTS, index=DISTRICTS.index(cur["district"]))
        area_type = st.selectbox("Area Type", ["Urban", "Semi-Urban", "Rural"], index=["Urban", "Semi-Urban", "Rural"].index(cur["area_type"]))
        occupation = st.selectbox("Occupation", OCCUPATIONS, index=OCCUPATIONS.index(cur["occupation"]))
        monthly_income_bdt = st.number_input("Monthly Income (BDT)", 8000.0, 150000.0, float(cur["monthly_income_bdt"]), step=1000.0)
        existing_mfs_loans = st.selectbox("Existing MFS Loans", [0, 1, 2, 3], index=int(cur["existing_mfs_loans"]))
    with c2:
        phone_brand = st.selectbox("Phone Brand", PHONE_BRANDS, index=PHONE_BRANDS.index(cur["phone_brand"]))
        phone_price_bdt = st.number_input("Phone Price (BDT)", 8000.0, 60000.0, float(cur["phone_price_bdt"]), step=500.0)
        down_payment_pct = st.slider("Down Payment (%)", 10, 50, int(round(cur["down_payment_pct"] * 100))) / 100.0
        tenor_months = st.selectbox("Tenor (Months)", [6, 9, 12], index=[6, 9, 12].index(int(cur["tenor_months"])))
        retailer_tier = st.selectbox("Retailer Tier", ["Tier-A", "Tier-B", "Tier-C"], index=["Tier-A", "Tier-B", "Tier-C"].index(cur["retailer_tier"]))
        shop_tenure_months = st.slider("Shop Tenure (Months)", 3, 72, int(cur["shop_tenure_months"]))
    with c3:
        sim_tenure_months = st.slider("SIM Tenure (Months)", 2, 120, int(cur["sim_tenure_months"]))
        mfs_active_months = st.slider("MFS Active (Months)", 1, 72, int(cur["mfs_active_months"]))
        mfs_monthly_inflow_bdt = st.number_input("MFS Monthly Inflow (BDT)", 1000.0, 200000.0, float(cur["mfs_monthly_inflow_bdt"]), step=1000.0)
        mfs_tx_count_30d = st.slider("MFS Tx Count (30d)", 1, 90, int(cur["mfs_tx_count_30d"]))
        mfs_balance_volatility = st.slider("MFS Balance Volatility", 0.05, 1.50, float(cur["mfs_balance_volatility"]), step=0.05)
        topup_regularity_score = st.slider("Top-up Regularity", 0.05, 0.99, float(cur["topup_regularity_score"]), step=0.05)
        utility_bill_paid_mfs = st.checkbox("Pays Utility Bills via MFS", value=bool(cur["utility_bill_paid_mfs"]))
        device_app_diversity = st.slider("Device App Diversity", 3, 35, int(cur["device_app_diversity"]))

    lang = st.radio("AI Explanation Language", ["English", "Bangla"], horizontal=True)
    submitted = st.form_submit_button("Score Applicant", type="primary")

if submitted or "last_score_res" not in st.session_state:
    payload = {
        "age": age,
        "district": district,
        "area_type": area_type,
        "occupation": occupation,
        "monthly_income_bdt": monthly_income_bdt,
        "existing_mfs_loans": existing_mfs_loans,
        "retailer_tier": retailer_tier,
        "shop_tenure_months": shop_tenure_months,
        "phone_brand": phone_brand,
        "phone_price_bdt": phone_price_bdt,
        "down_payment_pct": down_payment_pct,
        "tenor_months": tenor_months,
        "interest_rate_annual": 0.25,
        "sim_tenure_months": sim_tenure_months,
        "mfs_active_months": mfs_active_months,
        "mfs_monthly_inflow_bdt": mfs_monthly_inflow_bdt,
        "mfs_tx_count_30d": mfs_tx_count_30d,
        "mfs_balance_volatility": mfs_balance_volatility,
        "topup_regularity_score": topup_regularity_score,
        "utility_bill_paid_mfs": int(utility_bill_paid_mfs),
        "device_app_diversity": device_app_diversity,
    }
    st.session_state["last_score_res"] = score_applicant(payload)
    st.session_state["last_lang"] = lang

res = st.session_state["last_score_res"]
dec = res["decision"]
badge_cls = "badge-approve" if dec == "Approve" else ("badge-review" if dec == "Manual Review" else "badge-reject")

k1, k2, k3, k4 = st.columns(4)
with k1:
    kpi_card("6-Month PD", f"{res['pd']*100:.2f}%", "LightGBM calibrated risk")
with k2:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">Decision</div><div class="{badge_cls}">{dec}</div></div>', unsafe_allow_html=True)
with k3:
    kpi_card("Recommended Principal", f"৳{res['recommended_principal_bdt']:,.0f}", f"Down: {int(res['recommended_down_payment_pct']*100)}%")
with k4:
    kpi_card("Recommended EMI", f"৳{res['recommended_monthly_emi_bdt']:,.0f}", f"Tenor: {res['recommended_tenor_months']} mo")

left, right = st.columns(2)
with left:
    shap_df = res["shap_reasons"]
    fig_shap = px.bar(
        shap_df,
        x="shap_impact",
        y="feature",
        orientation="h",
        title="Top SHAP Risk Drivers (+ Increases Risk, - Reduces Risk)",
        color="direction",
        color_discrete_map={"increases_risk": CORAL, "reduces_risk": TEAL},
    )
    fig_shap.update_layout(yaxis=dict(autorange="reversed"))
    st.plotly_chart(style_plotly(fig_shap, height=340), use_container_width=True)

with right:
    st.subheader(f"🤖 Groq AI Explanation ({st.session_state.get('last_lang', 'English')})")
    exp = explain_decision(res, res["shap_reasons"], language=st.session_state.get("last_lang", "English"))
    st.info(exp["text"])
    st.caption(f"Source: {exp['source']} ({exp['model']}). LLM never modifies the score or decision.")
