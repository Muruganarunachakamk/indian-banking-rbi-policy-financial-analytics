# LinkedIn Showcase Pack

## 1. Professional Project Description (Short Summary / GitHub About)
> Quantitative event-study and interactive Streamlit research terminal analysing how all **31 NSE-listed Indian scheduled commercial banks** (12 PSBs + 19 Private & Small Finance Banks) react to **63 RBI Monetary Policy Committee (MPC) announcements** (`2016–2026`). Built with a preserved M1–M6 academic methodology, 120-session Market Model, cross-sectional OLS with HC1 & two-way clustered SEs, IIM Ahmedabad Fama–French 3F / Carhart 4F benchmarks, and a deterministically validated Gemini AI Treasury Desk.

---

## 2. Ready-to-Publish LinkedIn Post

```text
Do RBI repo-rate hikes and cuts actually move Indian bank stocks abnormally — and does ownership (PSB vs Private) or CASA ratio explain the reaction?

I transformed an academic M1–M6 financial econometrics study into an open-source, interactive Financial Analytics Terminal covering ALL 31 NSE-listed scheduled commercial banks (12 PSBs + 19 Private & Small Finance Banks) across 63 RBI MPC announcements (Oct 2016 – Dec 2026).

What the financial accuracy audit revealed (the most interesting part!):
• Fixing a subtle trading-calendar alignment bug (6 non-Nifty dates in Yahoo Finance, including Diwali Muhurat sessions) recovered 18 previously dropped RBI policy events — expanding the dataset from 540 stale observations to 1,901 verified bank-event pairs.
• On the incomplete 12-bank sample, announced repo-rate changes looked statistically significant (p = 0.004, R² = 0.082).
• On the FULL 31-bank, 63-event, calendar-corrected dataset (n = 465 post-FY24 obs), that apparent significance VANISHES (R² = 0.0002, HC1 p = 0.9252; two-way clustered p = 0.9673).
• Neither Hikes (+0.43%, p = 0.518), Cuts (+0.06%, p = 0.919), nor Holds (+0.13%, p = 0.610) show statistically significant event-level CAR[−1,+1] — confirmed across IIM Ahmedabad's Indian Fama–French 3-Factor and Carhart 4-Factor models.

Why this matters in real quantitative research:
Sample completeness, look-ahead controls (pairing FY24 CASA strictly with post-July 2024 events), and distinguishing announced changes from market surprises matter far more than chasing a low p-value.

What's inside the GitHub repo:
✅ Preserved M1–M6 Jupyter Notebook (original untouched + audited & executed)
✅ 8-page Interactive Streamlit + Plotly Financial Research Terminal
✅ Reusable quantitative engine (Market Model, OLS, HC1, VIF, Chronological Holdout, Two-Way Clustering, FF3/FF4)
✅ AI Treasury Desk (Gemini API + deterministic numeric/prose check + human sign-off gate)
✅ Complete 16-point Financial Audit & Validation Report + automated pytest suite

Note: All findings represent statistical associations, not causation or investment advice.

Explore the code & methodology on GitHub:
https://github.com/Muruganarunachakamk/indian-banking-rbi-policy-financial-analytics

#FinancialAnalytics #QuantitativeFinance #IndianBanking #RBI #MonetaryPolicy #Python #Streamlit #Plotly #Econometrics #DataScience #EventStudy #FinTech
```

---

## 3. 60-Second Project Demonstration Script

1. **0:00–0:10 — Hook & Executive Overview:** Open Page A (`Executive Overview`). Point to the live KPIs: 31 NSE-listed banks, 63 RBI MPC announcements up to 4 Dec 2026 (6.00% repo), 1,901 verified bank-event observations, and `R² = 0.0002`.
2. **0:10–0:22 — RBI Policy Cycles:** Switch to Page B (`RBI Policy Analysis`). Hover over the 2020 COVID cuts, 2022–23 tightening cycle, 2025 cuts, and Oct/Dec 2026 hikes; inspect the `AAR[−10,+10]` plot split by Hike/Cut/Hold.
3. **0:22–0:35 — Bank Comparison & PSB vs Private:** Open Page C (`Bank Comparison`). Compare SBI, HDFC Bank, ICICI Bank, Axis Bank, Kotak, plus a small finance bank (AU SFB) on normalised prices and CAR bars. Hop to Page D (`Public vs Private`).
4. **0:35–0:45 — Econometrics & Audit Rigor:** Open Page F (`Statistical Research`). Highlight HC1 robust SEs, VIF (~1.0), negative holdout R² (`-0.217`), two-way clustered SEs, and live IIM Ahmedabad Fama–French 3F/4F results.
5. **0:45–0:55 — AI Treasury Desk Governance:** Show Page G (`AI Treasury Desk`) — emphasise the strict deterministic validation & human approval gate (never shows `APPROVED` unless verified!).
6. **0:55–1:00 — Wrap:** Mention GitHub repo link, full audit report, and automated pytest suite.

---

## 4. Recommended Screenshot
- Capture: `assets/dashboard_executive_overview.png` (Page A — crisp desktop terminal view)
- Secondary carousel images:
  - `assets/dashboard_rbi_policy.png` (Page B)
  - `assets/dashboard_statistical_research.png` (Page F)
  - `assets/dashboard_casa_analysis.png` (Page E)
