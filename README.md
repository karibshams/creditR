# SahajScore — Smartphone-Financing Credit Risk Demo

> **Disclaimer:** **SahajScore** is an independent portfolio project built with **100% synthetic data** (`seed=42`). It is **not** SahajMobile's production system or data.

---

## 1. Project Overview & Business Problem

In Bangladesh, tens of millions of adults work in the informal economy (ride-sharing, garments, small retail, agriculture) without traditional payslips or bank credit histories. Smartphone financing lets these customers buy a device on 6–12 month installments with a 15–35% down payment, repaid via Mobile Financial Services (MFS).

The core business challenge is **underwriting without traditional bureau scores** while keeping defaults low enough for thin-margin device financing to remain profitable:
- **Too strict:** Rejects good first-time borrowers and hurts smartphone sales.
- **Too loose:** Triggers high 60+ Days Past Due (DPD) defaults and erodes unit economics.
- **Reactive collections:** Waiting until a borrower is 60+ DPD is too late; catching early slippage under 30 DPD enables proactive reminders.

**SahajScore** demonstrates an end-to-end credit risk system covering synthetic data generation, SQLite storage, leak-free ML modeling (Application PD + Early Warning), SHAP explainability, fairness auditing, unit-economics simulation, drift monitoring, and optional bilingual (English/Bangla) Groq LLM explanations.

---

## 2. What Was Built (Dashboard Pages)

The Streamlit app (`app.py`) uses a dark navy and teal theme with KPI cards and interactive Plotly charts across 5 pages:

1. **Portfolio (`pages/1_Portfolio.py`)**
   - Portfolio KPIs (100,000 synthetic loans, financed principal, mature 60+ DPD default rate).
   - Current DPD bucket distribution (`0 DPD`, `1-29 DPD`, `30-59 DPD`, `60+ DPD`).
   - Monthly vintage default-rate curve for mature cohorts.
   - Retailer channel risk by tier (`Tier-A`, `Tier-B`, `Tier-C`) and top risky retailers.
   - **AI Portfolio Review** button (sends aggregated stats only, never raw rows; English or Bangla).

2. **Applicant (`pages/2_Applicant.py`)**
   - 3 sample-customer buttons (Low Risk, Borderline, High Risk) plus an interactive underwriting form.
   - Real-time 6-month PD score, **Approve / Manual Review / Reject** decision, and recommended offer terms (principal, down payment, tenor, monthly EMI).
   - Top 6 local SHAP risk drivers chart.
   - Bilingual (**English / Bangla**) Groq AI explanation of the decision.

3. **Early Warning (`pages/3_Early_Warning.py`)**
   - Monitors active loans currently under 30 DPD (`hist_last_dpd < 30`) and ranks them by probability of reaching 30+ DPD in the next 30 days.
   - Adjustable risk threshold slider, district breakdown chart, and filterable watchlist table.

4. **Simulator (`pages/4_Simulator.py`)**
   - Interactive PD approval cutoff slider (`0.05`–`0.40`), recovery rate, annual funding cost, and operating cost per loan.
   - Computes Expected Loss (`PD × LGD × EAD`), interest revenue, funding cost, operating cost, recovery, and net profit on the out-of-time cohort, plus a Profit vs Expected Loss curve.

5. **Monitoring (`pages/5_Monitoring.py`)**
   - Population Stability Index (PSI) for PD scores and key features (baseline training vs recent cohort).
   - Out-of-time model comparison (Logistic Regression vs LightGBM), probability calibration curve, and fairness audit by **gender** and **district**.
   - **Update** button to ingest new labelled files from `data/incoming/`, retrain, promote only if OOT ROC-AUC improves, and log version history.

---

## 3. Step-by-Step Pipeline

| Step | WHAT was done | WHY | HOW | File |
| :--- | :--- | :--- | :--- | :--- |
| **1. Data** | Generated 100,000 loans (24 months), 65,000 customers, 400 retailers, 100,000 alt-data rows, and 638,459 repayments | Grounded in public Bangladesh telecom, MFS, and smartphone-price stats (`DATA.md`) | Vectorized NumPy generator with `seed=42`, saved as zstd Parquet (<50 MB each) | [`src/data_gen.py`](file:///d:/CSE599_THESIS/creditR/src/data_gen.py) |
| **2. SQL** | Built local SQLite database with indexes from Parquet files | Fast SQL aggregations for dashboard KPIs and vintage/DPD queries | Reads Parquet into `sahajscore.db` with indexes on IDs, dates, and districts | [`src/db.py`](file:///d:/CSE599_THESIS/creditR/src/db.py) |
| **3. Features** | Built leak-free Application & Early Warning feature tables | Prevent future repayment data or protected attributes (`gender`) from leaking into training | Joins tables at origination time; excludes immature loans (`is_mature_6m = 0`) and `gender`; EW uses repayments `<= 2025-12-01` | [`src/features.py`](file:///d:/CSE599_THESIS/creditR/src/features.py) |
| **4. Models** | Trained Logistic Regression & LightGBM (Application) and LightGBM (Early Warning) | Compare an interpretable linear baseline against gradient-boosted trees on time-based splits | Time-based split (`< 2025-03-01` train, `>= 2025-03-01` test for App; `< 2025-07-01` vs `>= 2025-07-01` for EW) | [`src/train.py`](file:///d:/CSE599_THESIS/creditR/src/train.py) |
| **5. Evaluation** | Computed ROC-AUC, PR-AUC, KS, Brier score, calibration bins, PSI, and fairness tables | Measure ranking power, probability accuracy, drift, and group parity | `scikit-learn` metrics + custom KS, quantile calibration, PSI, and group fairness | [`src/metrics.py`](file:///d:/CSE599_THESIS/creditR/src/metrics.py) |
| **6. SHAP** | Computed global feature importance and per-applicant local risk drivers | Explain *why* an applicant was approved, flagged for review, or rejected | `shap.TreeExplainer` on the LightGBM model, aggregated back to raw features | [`src/train.py`](file:///d:/CSE599_THESIS/creditR/src/train.py) |
| **7. Dashboard** | Built 5-page Streamlit app + scoring, simulator, early warning, and Groq modules | Turn models into an interactive underwriting, collections, and policy tool | `src/` handles all logic; `pages/` handles UI only with dark navy + teal styling | [`app.py`](file:///d:/CSE599_THESIS/creditR/app.py) |
| **8. Monitoring** | Added drift tracking (PSI) and gated incremental retraining from `data/incoming/` | Detect distribution shift and prevent worse models from reaching production | Validates schema/targets, retrains candidate LGBM, promotes only if OOT ROC-AUC improves | [`src/monitoring.py`](file:///d:/CSE599_THESIS/creditR/src/monitoring.py), [`src/updater.py`](file:///d:/CSE599_THESIS/creditR/src/updater.py) |

---

## 4. Why Logistic Regression & LightGBM, and Real Test Results

- **Logistic Regression** is the industry-standard credit scorecard baseline: fast, smooth, well-calibrated, and easy to audit.
- **LightGBM** captures non-linear interactions (e.g., high installment-to-income combined with high MFS balance volatility, or Tier-C retailers with low down payments) and pairs naturally with `TreeExplainer` for fast SHAP values.

**Observed Out-of-Time Test Results** (from `models/model_registry.json`):

| Task | Model | Test Rows | Base Rate | ROC-AUC | PR-AUC | KS | Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Application (60+ DPD in 6m)** | Logistic Regression | 18,402 | 6.53% | **0.7637** | **0.2199** | **0.3903** | 0.0562 |
| **Application (60+ DPD in 6m)** | LightGBM | 18,402 | 6.53% | **0.7622** | **0.2198** | **0.3850** | **0.0561** |
| **Early Warning (30+ DPD in 30d)** | LightGBM | 19,800 | 1.47% | **0.9785** | **0.7798** | **0.9357** | **0.0066** |

---

## 5. Key Terms in Simple Words

- **DPD (Days Past Due):** How many days late a borrower is on a scheduled installment.
- **PD (Probability of Default):** The model's estimated chance (0%–100%) that a loan will default (here, hit 60+ DPD within 6 months).
- **LGD (Loss Given Default):** The share of the owed balance actually lost after device locking and recovery (`LGD = 1 - Recovery Rate`, defaulted to 65%).
- **EAD (Exposure at Default):** The principal amount at risk when default occurs (in BDT).
- **ECL (Expected Credit Loss):** Average expected loss in BDT: `PD × LGD × EAD`.
- **PSI (Population Stability Index):** Measures how much today's applicants or scores have shifted compared to training data (`< 0.10` stable, `0.10–0.25` moderate shift, `>= 0.25` major shift).
- **SHAP (SHapley Additive exPlanations):** Breaks down an individual prediction into each feature's positive or negative push on risk.
- **Data Leakage:** Accidentally giving a model information at training time that would not exist when making a real decision (e.g., future repayment history).

---

## 6. How the Groq LLM Is Used (and What It Does Not Do)

- **What it does:** Using `groq` (default model `openai/gpt-oss-120b`, configurable via `GROQ_MODEL`), [`src/llm_explainer.py`](file:///d:/CSE599_THESIS/creditR/src/llm_explainer.py) translates an applicant's already-computed decision and top SHAP drivers into plain **English** or **Bangla**, and generates executive feedback on the Portfolio page from **aggregated KPIs only**.
- **What it NEVER does:**
  - It **never** computes, overrides, or modifies the PD score or the Approve/Review/Reject decision.
  - It **never** receives raw customer rows or PII during Portfolio Review.
  - If `GROQ_API_KEY` is missing or the API fails, the app automatically falls back to deterministic rule-based summaries.

---

## 7. How to Install, Run, Test, Update Data & Deploy

```bash
# 1. Clone and install dependencies
git clone https://github.com/karibshams/creditR.git
cd creditR
pip install -r requirements.txt

# 2. Configure environment (optional Groq API key)
cp .env.example .env
# Edit .env to add your GROQ_API_KEY

# 3. Generate synthetic data, build SQLite, and train models (optional — pre-generated in repo)
python -m src.data_gen
python -m src.db
python -m src.train

# 4. Run the full test suite
pytest -v

# 5. Launch the Streamlit dashboard
streamlit run app.py
```

- **Updating Data:** Drop a labelled `.parquet` or `.csv` file (containing `APP_ALL_FEATURES`, `origination_date`, and `default_60dpd_6m`) into `data/incoming/` and click **Update** on the **Monitoring** page.
- **Deploying:** Ready for Streamlit Community Cloud or Docker (`streamlit run app.py`); add `GROQ_API_KEY` in Streamlit Secrets (`.streamlit/secrets.toml`, gitignored) or environment variables.

---

## 8. Folder Structure & Flow Diagram

```text
creditR/
├── app.py                     # Streamlit entrypoint
├── pages/
│   ├── 1_Portfolio.py         # Portfolio KPIs, DPD, vintages, retailer risk, AI review
│   ├── 2_Applicant.py         # Scoring form, samples, offer, SHAP, Bangla/English AI
│   ├── 3_Early_Warning.py     # <30 DPD watchlist ranked by 30-day slip risk
│   ├── 4_Simulator.py         # Cutoff slider, EL (PD*LGD*EAD), profit & cost curve
│   └── 5_Monitoring.py        # PSI, AUC/PR-AUC/KS, calibration, fairness, Update button
├── src/
│   ├── config.py              # Paths, economics defaults, Groq config
│   ├── data_gen.py            # Seeded 100k-loan synthetic data generator
│   ├── db.py                  # SQLite builder & query helpers
│   ├── features.py            # Leak-free feature engineering (no gender)
│   ├── metrics.py             # ROC-AUC, PR-AUC, KS, calibration, PSI, fairness
│   ├── train.py               # LR + LGBM training, SHAP, model_registry.json
│   ├── scoring.py             # Applicant scoring, decisioning & sample profiles
│   ├── llm_explainer.py       # Groq bilingual explainer + deterministic fallback
│   ├── portfolio_analytics.py # SQLite portfolio queries
│   ├── early_warning.py       # Active <30 DPD risk scoring
│   ├── simulator.py           # Cutoff & unit-economics simulator
│   ├── monitoring.py          # PSI drift & registry loader
│   ├── updater.py             # Incoming batch validation & safe model promotion
│   └── ui_theme.py            # Dark navy + teal CSS and Plotly styling
├── data/                      # Compressed Parquet files + incoming/
├── models/                    # Saved .joblib models & model_registry.json
├── tests/                     # 16 pytest tests across data, ML, UI logic, updates
├── DATA.md                    # Public Bangladesh sources & synthetic assumptions
├── SPEC.md                    # Project specification
└── requirements.txt
```

```mermaid
flowchart LR
    A["src/data_gen.py (Synthetic 100k Loans)"] --> B["data/*.parquet (<50 MB)"]
    B --> C["src/db.py (SQLite)"]
    C --> D["src/features.py (No Leakage / No Gender)"]
    D --> E["src/train.py (LR & LightGBM + SHAP)"]
    E --> F["models/*.joblib + model_registry.json"]
    F --> G["pages/1..5 (Streamlit + Plotly)"]
    F --> H["src/llm_explainer.py (Groq Bangla/English)"]
    I["data/incoming/"] --> J["src/updater.py (Promote Only If Better)"]
    J --> F
```

---

## 9. Limitations

1. **Synthetic Data:** All 100,000 loans, customers, retailers, and repayments are synthetically generated (`seed=42`) from public market assumptions—not real borrower records.
2. **Not SahajMobile's System:** This is an independent portfolio demonstration and does not represent SahajMobile's proprietary models, underwriting rules, or portfolio performance.
3. **Reject Inference:** Because only approved/funded loans have observed repayment outcomes, the models are trained on funded-loan cohorts without reject inference adjustment for declined applicants.
