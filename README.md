# RBI Monetary Policy Impact on Indian Listed Banks

**A Quantitative Event-Study & Interactive Financial Analytics Research Platform** covering **all 31 NSE-listed Indian scheduled commercial banks** (`12 Public Sector Banks + 19 Private Sector & Small Finance Banks`) benchmarked to **Nifty 50 (`^NSEI`)** across **63 RBI Monetary Policy Committee (MPC) announcements** (`October 2016 – December 2026`).

[![Python](https://img.shields.io/badge/Python-3.12+-0F2942?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-0D9488?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Plotly](https://img.shields.io/badge/Charts-Plotly-1E4266?logo=plotly&logoColor=white)](https://plotly.com)
[![License: MIT](https://img.shields.io/badge/Research-Academic%20%2F%20Educational-B45309)](#14-disclaimer)

---

## 1. Project Overview

This repository transforms an academic `M1–M6` financial analytics project (`Financial_Analytics_Topic6_All_Listed_Banks_COMPLETE.ipynb`) into a fully audited, reproducible, modular, and interactive institutional-style financial research terminal.

The **original academic notebook is preserved intact** (`notebooks/Financial_Analytics_Topic6_All_Listed_Banks_ORIGINAL.ipynb`) alongside the **audited and executed M1–M6 notebook** at the repository root, a reusable Python econometrics package (`utils/`), an 8-page Streamlit + Plotly dashboard (`app.py`, `dashboard/`), automated `pytest` tests (`tests/`), and a complete 16-point **Financial Accuracy Audit & Validation Report** (`docs/FINANCIAL_AUDIT_AND_VALIDATION_REPORT.md`).

### Headline Audited Findings (`Data Cut-off: 2026-12-24`)

| Metric | Value | Notes |
|---|---:|---|
| NSE-Listed Banks | **31 / 31** | 12 PSBs + 19 Private & SFBs (zero unavailable tickers) |
| RBI MPC Announcements | **63** | `2016-10-04` to `2026-12-04` (10 Hikes, 13 Cuts, 40 Holds) |
| Bank-Event Observations | **1,901** | Fixed canonical Nifty calendar (`2,665` trading sessions) |
| Hike Mean CAR[−1,+1] | **+0.430%** | `t = +0.672`, `p = 0.5185` (not significant) |
| Cut Mean CAR[−1,+1] | **+0.059%** | `t = +0.104`, `p = 0.9188` (not significant) |
| Hold Mean CAR[−1,+1] | **+0.125%** | `t = +0.515`, `p = 0.6097` (not significant) |
| Baseline OLS `R²` / Adj. `R²` | **0.0002 / −0.0063** | Post-FY24 (`≥ 2024-07-01`), `n = 465` bank-event obs |
| `Repo_Change_bps` (HC1 `p`) | **0.000006** (`p = 0.9252`) | Two-way clustered `p = 0.9673` |
| Chronological Holdout `R²` | **−0.2172** | 80/20 split by event date (`12 train → 3 test`) |

> **Key Audit Insight:** Fixing a subtle Yahoo Finance trading-calendar alignment bug (6 non-Nifty dates including Diwali Muhurat sessions) recovered **18 previously dropped RBI policy events**. On the full 31-bank, 63-event sample, the apparent significance seen in an earlier stale 12-bank run (`R² = 0.0816`, `p = 0.004`) disappears completely.

---

## 2. Research Question

> When the Reserve Bank of India's Monetary Policy Committee (MPC) raises, cuts, or holds the policy repo rate, which listed Indian bank shares experience abnormal returns, and do those reactions differ systematically by ownership type (**PSB vs. Private**) and **CASA ratio**?

---

## 3. Research Objectives

1. Construct a survivorship-transparent, calendar-aligned daily return panel for all 31 NSE-listed SCBs and Nifty 50 (`2016–2026`).
2. Estimate bank-event-specific Market Models over exactly **120 trading sessions** (`[−130, −11]`) and compute `AR`, `CAR[−1,+1]`, and `CAR[0,+5]`.
3. Evaluate event-level `AAR[−10,+10]` trajectories and one-sample t-tests separately for Hikes, Cuts, and Holds.
4. Estimate look-ahead-free cross-sectional OLS (`≥ 2024-07-01` for fixed FY24 CASA) with HC1 robust SEs, VIF, residuals, chronological holdout `R²`, and bank × event two-way clustered SEs.
5. Cross-check Market Model findings against **IIM Ahmedabad's Indian Fama–French 3-Factor and Carhart 4-Factor** models.
6. Implement a governed **AI Treasury Desk (M6)** using Google Gemini with deterministic Python numeric/prose checks and explicit human sign-off.

---

## 4. Bank Universe (31 NSE-Listed Scheduled Commercial Banks)

- **12 Public Sector Banks (PSBs):** SBI (`SBIN.NS`), Bank of Baroda (`BANKBARODA.NS`), Punjab National Bank (`PNB.NS`), Canara Bank (`CANBK.NS`), Union Bank (`UNIONBANK.NS`), Bank of India (`BANKINDIA.NS`), Indian Bank (`INDIANB.NS`), Central Bank of India (`CENTRALBK.NS`), Indian Overseas Bank (`IOB.NS`), UCO Bank (`UCOBANK.NS`), Bank of Maharashtra (`MAHABANK.NS`), Punjab & Sind Bank (`PSB.NS`).
- **19 Private Sector & Small Finance Banks:** HDFC Bank (`HDFCBANK.NS`), ICICI Bank (`ICICIBANK.NS`), Axis Bank (`AXISBANK.NS`), Kotak Mahindra Bank (`KOTAKBANK.NS`), IndusInd Bank (`INDUSINDBK.NS`), Federal Bank (`FEDERALBNK.NS`), Yes Bank (`YESBANK.NS`), IDFC First Bank (`IDFCFIRSTB.NS`), Bandhan Bank (`BANDHANBNK.NS`*), RBL Bank (`RBLBANK.NS`*), IDBI Bank (`IDBI.NS` — reclassified Private w.e.f. 21 Jan 2019), Karur Vysya Bank (`KARURVYSYA.NS`), City Union Bank (`CUB.NS`), South Indian Bank (`SOUTHBANK.NS`), Karnataka Bank (`KTKBANK.NS`), DCB Bank (`DCBBANK.NS`), Jammu & Kashmir Bank (`J&KBANK.NS`), AU Small Finance Bank (`AUBANK.NS`*), Equitas Small Finance Bank (`EQUITASBNK.NS`*).
- **Market Benchmark:** Nifty 50 (`^NSEI`).

\* *Post-2016 IPO listings enter the dataset automatically once 130 trading sessions accrue (`RBLBANK`: 60/63, `AUBANK`: 55/63, `BANDHANBNK`: 50/63, `EQUITASBNK`: 35/63 events). Zero missing values are fabricated.*

---

## 5. Data Sources

- **RBI MPC Policy History (`2016–2026`):** Embedded `rates-mpc.csv` (`measure.thisindianlife.today/data/rates-mpc/`) + official RBI Press Releases (`prid=63742` Oct 7, 2026; `prid=64116` Dec 4, 2026).
- **Daily Equity Prices:** Yahoo Finance via `yfinance` (`auto_adjust=True`), `2016-03-01` onward, cached locally with retrieval timestamps in `data/market_data_metadata.json`.
- **Factor Benchmark:** IIM Ahmedabad Indian Fama–French & Momentum Factor Library (Agarwalla, Jacob & Varma), daily survivorship-bias-adjusted series (`1993-10-04` to `2026-03-30`, `8,062` rows).
- **CASA Snapshot:** Fixed FY24/Q4FY24 disclosures (`as of 31 March 2024`), explicitly tagged by source tier (`Primary`, `Rating Agency`, `Secondary`, `IR Portal`) in Dashboard Tab E & H.

---

## 6. Research Methodology

- **Market Model (`[−130, −11]`, exactly 120 sessions):**  
  `R_it = α_ie + β_ie · R_mt + ε_it`
- **Abnormal & Cumulative Abnormal Returns:**  
  `AR_iet = R_iet − (α̂_ie + β̂_ie · R_mt)`  
  `CAR_ie[−1,+1] = Σ AR_iet` (and robustness `CAR_ie[0,+5]`)
- **Cross-Sectional OLS (events `≥ 2024-07-01`):**  
  `CAR_ie = γ₀ + γ₁ · RepoChange_bps + γ₂ · PSB_i + γ₃ · CASA_i + u_ie`
- **Robustness & Inference:** HC1 robust SEs, VIF, residuals vs fitted, 80/20 chronological holdout by event date, bank × event two-way clustered SEs, Union Budget proximity audit, and FF3/Carhart 4F event-study benchmarks.

---

## 7. M1–M6 Notebook Structure (Preserved)

| Module | Title | Purpose |
|---|---|---|
| **M1** | Data In | Load RBI MPC chronology (63 events) and download 31 NSE banks + Nifty 50 prices |
| **M2** | Clean Data & Build Variables | Canonical Nifty trading-calendar returns, cleaning audit, FY24 CASA metadata |
| **M3** | Explore the Data | Return correlation matrix, normalised price trends, daily return distributions |
| **M4** | Market Model, AR, CAR & OLS | 120-session Market Model, `AAR[−10,+10]`, t-tests, OLS, Fama–French 3F/4F |
| **M5** | Diagnostics & Robustness | Budget overlap screen, `CAR[0,+5]` paired test, HC1 SEs, VIF, holdout `R²`, 2-way cluster |
| **M6** | AI Treasury Desk | Fact-pack → Gemini draft → deterministic numeric/prose check → human sign-off gate |

---

## 8. Dashboard Features (8 Interactive Pages)

- **A. Executive Overview:** Live KPIs, repo-rate trajectory, decision breakdown, event-level CAR timeline, CSV & Markdown downloads.
- **B. RBI Policy Analysis:** Interactive MPC rate step chart, Hike/Cut/Hold `AAR[−10,+10]`, `CAR` window boxplots, notable events table.
- **C. Bank Performance Comparison:** Searchable 31-bank selector, normalised performance vs Nifty 50, single-bank adjusted close, return IQR boxplots, correlation heatmap.
- **D. Public vs Private Banks:** Sector KPIs, decision-wise grouped comparison, summary metrics, cross-bank ranked CAR bar chart.
- **E. CASA Analysis:** Ranked FY24 CASA bar chart, CASA vs CAR scatter with linear fit, tiered source & disclosure link table.
- **F. Statistical Research:** Tabbed view of M4 OLS/HC1, M5 VIF/Residuals/Holdout, `CAR[0,+5]` & 2-way clustering, and live IIMA FF3/FF4 results.
- **G. AI Treasury Desk:** Live Gemini integration (uses `GEMINI_API_KEY` env/secret), strict numeric/prose check, gated human sign-off.
- **H. Data & Sources:** Full 31-bank availability matrix, M2 cleaning audit log, official RBI/CASA/Yahoo references, limitations.

---

## 9. Technology Stack

- **Data & Econometrics:** Python 3.12+, `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `yfinance`
- **Dashboard & Visuals:** `streamlit`, `plotly`, `matplotlib`, `seaborn`
- **AI Governance:** `google-genai` (optional, key never committed)
- **Testing & Reproducibility:** `pytest`, `jupyter`, `nbconvert`

---

## 10. Installation Instructions

```bash
git clone https://github.com/Muruganarunachakamk/indian-banking-rbi-policy-financial-analytics.git
cd indian-banking-rbi-policy-financial-analytics

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # Dashboard runtime (fast)
pip install -r requirements-dev.txt  # Optional: Jupyter Notebook & pytest
```

*(Optional — for M6 AI Treasury Desk):* copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your `GEMINI_API_KEY`, or export `GEMINI_API_KEY` as an environment variable.

---

## 11. How to Run the Dashboard & Tests

```bash
# Launch the interactive Streamlit terminal
streamlit run app.py

# Run automated financial calculation tests
python -m pytest -v

# Execute the audited M1–M6 Jupyter Notebook
jupyter nbconvert --to notebook --execute --inplace Financial_Analytics_Topic6_All_Listed_Banks_COMPLETE.ipynb
```

---

## 12. Screenshots (PC & Mobile Optimised)

### Executive Overview (Desktop BI Terminal)
![Executive Overview](assets/dashboard_executive_overview.png)

### Interactive Bank Scorecard (Inline Sparklines & CASA Progress Bars)
![Bank Scorecard](assets/dashboard_bank_comparison.png)

### Public vs Private Sector Spread & Risk–Reaction Quadrant
![PSB vs Private](assets/dashboard_psb_private.png)

### Mobile Phone View (`390×844` — 2×2 KPI Grid & Zoom-Locked Charts)
![Mobile Overview](assets/dashboard_mobile_overview.png)

---

## 13. Directory Structure

```text
indian-banking-rbi-policy-financial-analytics/
├── app.py                                              # Streamlit dashboard entry point
├── Financial_Analytics_Topic6_All_Listed_Banks_COMPLETE.ipynb   # Audited & executed M1–M6 notebook
├── requirements.txt
├── .gitignore
├── .streamlit/
│   ├── config.toml                                     # Institutional theme
│   └── secrets.toml.example                            # Safe API key template
├── notebooks/
│   └── Financial_Analytics_Topic6_All_Listed_Banks_ORIGINAL.ipynb  # Untouched original backup
├── utils/
│   ├── constants.py                                    # 31 banks, tickers, RBI CSV, FY24 CASA metadata
│   ├── data_loader.py                                  # Cached yfinance, RBI & IIMA FF factor loaders
│   ├── event_study.py                                  # M2–M5 quantitative engine
│   └── ai_desk.py                                      # M6 Gemini, numeric check & sign-off gate
├── dashboard/
│   ├── styles.py                                       # Terminal CSS & Plotly theme
│   ├── charts.py                                       # Interactive Plotly visual library
│   └── views.py                                        # Pages A–H renderers
├── data/                                               # Verified cached snapshots & retrieval metadata
├── exports/                                            # Executed notebook & study CSV exports
├── assets/                                             # Dashboard screenshots
├── docs/
│   ├── FINANCIAL_AUDIT_AND_VALIDATION_REPORT.md        # Full 16-point audit report
│   └── LINKEDIN_SHOWCASE_PACK.md                       # Ready-to-publish LinkedIn post & demo script
└── tests/
    └── test_financial_calculations.py                  # Automated pytest suite
```

---

## 14. Limitations & Disclaimer

- **Association ≠ Causation:** Event-study regressions quantify statistical associations around announcements, not causal impacts.
- **Actual Rate Change ≠ Policy Surprise:** Repo-rate changes are observed decisions, not surprises relative to market expectations.
- **Fixed FY24 CASA Snapshot:** Applied only to events on/after `2024-07-01` in OLS to prevent look-ahead bias; not a historical quarterly panel.
- **Structural Breaks:** PSB mergers (2017–2020), IDBI reclassification (Jan 2019), Yes Bank reconstruction (Mar 2020), and HDFC Ltd merger (Jul 2023) affect long-horizon comparability.
- **Disclaimer:** This project is strictly for academic research and portfolio demonstration. Nothing herein constitutes financial, legal, or investment advice.
