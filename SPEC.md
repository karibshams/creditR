# SahajScore — Project Specification

Build "SahajScore", a smartphone-financing credit risk demo (independent portfolio project, not SahajMobile's system).

REPO: https://github.com/karibshams/creditR.git

## SECRET RULES (do first)
- Create `.gitignore` (`.env`, `.streamlit/secrets.toml`, `*.db`) before the first commit.
- Put the key only in `.env`. Never in code, README, `SPEC.md` or commits. Add `.env.example`.
- Before every push, search tracked files and staged changes for `"gsk_"`. Stop if found.

## STACK
Python, pandas, SQLite, scikit-learn, LightGBM, SHAP, Plotly, Streamlit, joblib, pytest, groq. Nothing extra.

## STRUCTURE
`src/` holds all logic, `pages/` holds UI only, plus `data/`, `models/`, `tests/`. Modular, no dead code.

## DATA
- Research public sources on Bangladesh smartphone financing and credit risk. Record sources and assumptions in `DATA.md`.
- Generate with a seeded Python script: 100,000 loans over 24 months, plus customers, retailers, repayments, alternative data. Add realistic noise. Label it SYNTHETIC.
- Save compressed parquet in `data/` (each file under 50 MB). Build SQLite from it.

## ML
- Application target: 60+ DPD within 6 months. Exclude immature loans.
- Early warning target: currently under 30 DPD, reaches 30+ DPD in next 30 days.
- No leakage. Time-based split.
- Logistic Regression vs LightGBM. ROC-AUC, PR-AUC, KS, calibration. SHAP.
- Fairness: compare approval and default rates by district and gender; do not use gender as a feature.

## UPDATES
- New labelled file in `data/incoming/` + "Update" button: validate, retrain, replace model only if better, log version.

## DASHBOARD (premium dark navy + teal, clean KPI cards, Plotly)
1. Portfolio: DPD, default rate, vintage, retailer risk
2. Applicant: sample-customer buttons + form, PD, Approve/Review/Reject, offer, SHAP reasons
3. Early Warning: risky customer list
4. Simulator: cutoff slider, expected loss (PD*LGD*EAD), profit after funding, operating cost and recovery
5. Monitoring: PSI, AUC, calibration, fairness

## GROQ (model `openai/gpt-oss-120b`, configurable)
- Explain each decision in Bangla or English (toggle).
- "AI Portfolio Review" button: feedback from aggregated stats only, never raw rows.
- LLM never changes the score or decision. App must work if Groq fails.

## PROCESS
5 phases: data, ML, dashboard, business pages, testing + README. After each phase: run, test, fix, commit, push. Do not continue if tests fail.

## README
Rewrite `README.md` to clearly explain the whole project in simple English.
First inspect the actual code. Write only what really exists and works. Do not invent features or scores.
Include, in this order:
1. Project overview and the business problem
2. What was built (each dashboard page)
3. Step by step: data -> SQL -> features -> models -> evaluation -> SHAP -> dashboard -> monitoring. For each step: WHAT was done, WHY, HOW, and which file does it
4. Why Logistic Regression and LightGBM, and the real test results
5. Key terms in simple words: DPD, PD, LGD, EAD, ECL, PSI, SHAP, data leakage
6. How the Groq LLM is used, and what it does not do
7. How to install, run, test, update data and deploy
8. Folder structure and a simple Mermaid flow diagram
9. Limitations: synthetic data, not SahajMobile's system, reject inference
