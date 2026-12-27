# Financial Accuracy Audit & Validation Report

**Project:** Financial Analytics — RBI Monetary Policy Impact on Indian Listed Banks (M1–M6)  
**Audit Date:** 27 December 2026 (Market Data Cut-off: `2026-12-24`)  
**Auditor Role:** Senior Financial Data Analyst / Quantitative Researcher

---

## Executive Summary of Audit Findings

The attached academic research notebook (`Financial_Analytics_Topic6_All_Listed_Banks_COMPLETE.ipynb`) follows a rigorous, faculty-prescribed event-study framework (`M1–M6`). However, the technical and financial audit uncovered **five material issues** — most notably a **trading-calendar return alignment defect** that silently wiped out **18 entire RBI MPC policy announcements**, plus **stale saved outputs** reflecting an older 12-bank sample rather than the expanded 31-bank universe.

Once corrected and re-executed across **all 31 NSE-listed scheduled commercial banks** (`12 PSBs + 19 Private & Small Finance Banks`) and **all 63 RBI MPC announcements (`2016-10-04` to `2026-12-04`)**, the empirical findings shift dramatically: the apparent post-FY24 significance of `Repo_Change_bps` (`p = 0.004`, `R² = 0.0816`) observed in the stale 12-bank output **completely disappears** (`p = 0.9252`, `R² = 0.0002`, `Adj. R² = -0.0063` across `n = 465` bank-event observations).

---

## 16-Point Technical & Financial Audit Matrix

| # | Audit Check | Status | Findings & Verification | Action / Correction Taken |
|---|---|---|---|---|
| 1 | **RBI MPC Policy Dates** | Verified | 63 announcements (`2016-10-04` to `2026-12-04`) verified against RBI archive & press releases, including `2026-10-07` (`prid=63742`) and `2026-12-04` (`prid=64116`). | Fixed URL casing typo (`scriptS` → `scripts`) and attached `prid=63742` explicitly to `2026-10-07`. |
| 2 | **Repo-Rate Changes & Classifications** | Verified | 10 Hikes (`> 0 bps`), 13 Cuts (`< 0 bps`), 40 Holds (`= 0 bps`). Latest: `+50 bps` hike on `2026-12-04` to `6.00%` (SDF `5.75%`, MSF `6.25%`, stance *calibrated tightening*). | Confirmed exact monotonicity and sign consistency via automated `pytest` checks. |
| 3 | **Yahoo Finance Tickers & Adjusted Prices** | Verified | All **31 / 31** NSE bank tickers (`*.NS`) + Nifty 50 (`^NSEI`) retrieved cleanly with `auto_adjust=True`. Zero unavailable tickers. | Reconciled cell comment typo in M1.2 (`"17 NSE-listed banks"` → actual count is **19** Private/SFBs, totaling **31** unique banks). |
| 4 | **Missing Data & Duplicate Dates** | Verified | Zero duplicate trading dates; zero non-positive prices; zero internal missing prices across all 31 banks post-IPO. 4 post-2016 IPOs show honest partial history (`RBL`, `AU SFB`, `Bandhan`, `Equitas SFB`). | Full 31-bank availability status table exported and displayed in Dashboard Tab H. No missing observations fabricated. |
| 5 | **Trading Calendar Alignment** | **Critical Bug Fixed** | Raw Yahoo Finance download contained **6 non-Nifty dates** (`2016-08-12`, `2018-01-01`, `2019-01-01`, `2019-10-27` Diwali Muhurat, `2020-11-14` Diwali Muhurat, `2026-01-15`). Computing `pct_change()` *before* restricting to valid Nifty dates introduced 6 internal `NaN`s in Nifty returns, dropping **18 entire RBI events**. | Reindexed prices onto valid Nifty 50 exchange sessions (`2,665` sessions) **before** computing `pct_change(fill_method=None)`. Eliminated all internal Nifty `NaN` returns and recovered all **63 / 63** events (`1,901` bank-event obs). |
| 6 | **Exactly 120 Estimation Sessions `[-130, -11]`** | Verified | Every retained bank-event pair has `Estimation_N == 120` strictly prior to `t-10`. Only 1 bank-event pair (`2018-10-05`, Bandhan Bank) had `119` sessions (legitimately 1 day shy post-IPO). | Verified with `pytest`: `(res.car_df["Estimation_N"] == 120).all()`. |
| 7 | **Abnormal Return (AR) Calculations** | Verified | `AR_iet = R_iet - (alpha_ie + beta_ie * R_mt)` computed per bank-event pair. Extreme single-day returns (> 25%) were audited and confirmed as genuine historical events (`2017-10-25` PSB recapitalization, `Mar 2020` Yes Bank/COVID shock, `2025-03-11` IndusInd derivative disclosure). | Preserved outliers intact in the sample per M3/M4 academic protocol. |
| 8 | **CAR[-1,+1] and CAR[0,+5]** | Verified | Exact arithmetic sum of daily ARs across complete windows (`[-1,0,+1]` and `[0,+1,+2,+3,+4,+5]`). Verified automatically against `abnormal_returns_df` for sample bank-events. | Confirmed identical between modular Python engine and executed notebook. |
| 9 | **CASA FY24 Values & Disclosure Dates** | Partially Verified (Tiered) | **11 banks** verified against primary filings/annual reports or rating agencies (CRISIL/CARE); **4 banks** cross-checked against secondary compilations (minor 0.01–0.10 pp rounding diffs documented); **9 banks** retain original notebook figures with generic IR portal URLs (*direct PDF link unverified in this audit*). | Added explicit `Source_Type` and `Audit_Status` columns in Dashboard Tab E & H. Look-ahead cutoff strictly enforced at `2024-07-01`. |
| 10 | **Cross-Sectional OLS Specifications** | Verified | `CAR_m11 ~ Repo_Change_bps + Is_PSB + CASA_Ratio_Pct` restricted to `Event_Date >= 2024-07-01` (`n = 465`, 15 events × 31 banks). `R² = 0.0002`, `Adj. R² = -0.0063`. | Re-executed cleanly on full 31-bank universe; zero look-ahead bias confirmed. |
| 11 | **HC1 Robust Standard Errors** | Verified | Identical point estimates to conventional OLS; HC1 SEs properly account for heteroskedasticity (`Repo_Change_bps p = 0.9252`, `Is_PSB p = 0.7786`, `CASA_Ratio_Pct p = 0.8640`). | Exported in `M4_OLS_HC1_Robust_Results.csv` and displayed in Dashboard Tab F. |
| 12 | **VIF & Residual Diagnostics** | Verified | `Repo_Change_bps = 1.000`, `Is_PSB = 1.072`, `CASA_Ratio_Pct = 1.072` (zero multicollinearity). Residuals-vs-fitted plot generated interactively in Plotly. | Documented & displayed clearly in Tab F. |
| 13 | **Chronological Holdout Testing** | Verified | 80/20 split by `Event_Date` (12 train events through `2026-06-05`, `n=372` → 3 test events from `2026-08-05`, `n=93`). `Train R² = 0.0270`, `Holdout R² = -0.2172`. | Confirms low out-of-sample predictive power (expected in short-horizon event studies). |
| 14 | **Bank × Event Two-Way Clustered Sensitivity** | Verified | `cov_cluster_2groups` executed with zero negative variance clipping. `Repo_Change_bps p = 0.9673`, `Is_PSB p = 0.8747`, `CASA_Ratio_Pct p = 0.8321`. | Caveated with finite-cluster asymptotic normal warning. |
| 15 | **Fama–French 3F & Carhart 4F Extension** | Verified (Live IIMA Data) | Loaded IIM Ahmedabad daily survivorship-bias-adjusted factor library (`2026-03_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv`, `8,062` rows: `1993-10-04` to `2026-03-30`). Covers 58 / 63 MPC events (8 Hikes, 13 Cuts, 37 Holds). No decision type is significant at α = 0.05. | Added mixed-date parsing (`format="mixed"`) and local caching. Post-`2026-03-30` events gracefully excluded until IIMA publishes an updated CSV. |
| 16 | **Gemini Numerical Check & Human Sign-Off** | Fixed Gate | Original notebook markdown referenced `gemini-2.5-flash` while code used `gemini-3.5-flash-lite`; Cell 33 hardcoded `HUMAN_SIGNOFF = "APPROVED"` despite output showing `PENDING`. | Reconciled fallback list (`gemini-2.5-flash` first), made headless runs non-blocking (no `getpass` hang), defaulted `HUMAN_SIGNOFF = "PENDING"`, and enforced strict sign-off gating in both notebook and Streamlit dashboard. |

---

## Reconciling Stale 12-Bank Output vs. Corrected 31-Bank Output

| Metric | Original Saved Notebook Output (Stale/Buggy) | Corrected Live 31-Bank Run (`2026-12-24`) | Why It Changed |
|---|---|---|---|
| Active Banks | 12 | **31** (12 PSB + 19 Private/SFB) | Re-executed after full universe expansion |
| Distinct MPC Events (CAR) | 45 | **63** (10 Hike, 13 Cut, 40 Hold) | Fixed Nifty calendar `NaN` gap bug |
| Bank-Event CAR Observations | 540 | **1,901** | Full 31 banks × 63 events (minus pre-IPO absences) |
| Post-FY24 OLS Observations | 144 (12 events × 12 banks) | **465** (15 events × 31 banks) | Recovered Feb/Apr/Jun 2026 + full 31-bank cross-section |
| OLS In-Sample `R²` | `0.0816` | **`0.0002`** | Large-cap/blue-chip subset bias removed |
| OLS `Repo_Change_bps` (HC1 `p`) | `0.000203` (`p = 0.0039`) | **`0.000006` (`p = 0.9252`)** | Effect disappears on full universe & all events |
| OLS `Is_PSB` (HC1 `p`) | `0.000097` (`p = 0.9770`) | **`0.000648` (`p = 0.7786`)** | Consistently insignificant |
| OLS `CASA_Ratio_Pct` (HC1 `p`) | `0.000628` (`p = 0.0836`) | **`-0.000027` (`p = 0.8640`)** | Consistently insignificant |
| Holdout `R²` (80/20) | `-0.2370` | **`-0.2172`** | Consistently negative out-of-sample |
| M5 Paired Test `p`-value | `0.2531` (n=45) | **`0.4699` (n=63)** | No significant diff between `[−1,+1]` and `[0,+5]` |

---

## Bank Classification & Structural Break Notes

1. **IDBI Bank (`IDBI.NS`):** Reclassified from Public Sector Bank to Private Sector Bank by RBI w.e.f. **21 January 2019** (`PR2194_14032019`) following LIC's 51% controlling acquisition.
2. **Jammu & Kashmir Bank (`J&KBANK.NS`):** Classified as a **Private Sector SCB** per RBI taxonomy despite majority ownership by the Government of Jammu & Kashmir.
3. **2017–2020 PSB Mergers:** Continuous acquirer tickers used (`SBIN.NS`, `BANKBARODA.NS`, `PNB.NS`, `CANBK.NS`, `UNIONBANK.NS`, `INDIANB.NS`).
4. **HDFC Bank (`HDFCBANK.NS`):** Amalgamated with HDFC Ltd effective **1 July 2023**, causing a structural shift in its CASA ratio (`~44.4%` → `38.2%`).
5. **Post-2016 IPOs (Partial History — Zero Fabrication):**
   - `RBLBANK.NS` (listed `2016-08-31`): `60 / 63` events
   - `AUBANK.NS` (listed `2017-07-11`): `55 / 63` events
   - `BANDHANBNK.NS` (listed `2018-03-27`): `50 / 63` events
   - `EQUITASBNK.NS` (listed `2020-11-02`): `35 / 63` events

---

## Union Budget Proximity Audit (M5 Screen)

The original M5 screen flags overlap on `[t-1, t+5]`, yielding **0 exclusions**. Our expanded audit adds a `Budget_Within_5_Pre_Sessions` flag showing that **9 February MPC announcements** (`2017`–`2021`, `2023`–`2026`) occur **2–5 trading sessions after** the 1 February Union Budget presentation (`2022-02-10` is 7 sessions after). While outside `[t-1, t+5]`, Budget news sits inside the `[−10, −2]` pre-event AAR window and should be acknowledged when interpreting pre-announcement drift.

---

## Key Methodological Limitations

1. **Association vs. Causation:** Market-model event studies isolate excess returns relative to Nifty 50; they do **not** prove causality.
2. **Actual Rate Change vs. Market Surprise:** Without a complete historical OIS/consensus poll expectation series, announced repo changes (`ΔRepo_e`) cannot distinguish anticipated decisions from true surprises.
3. **Fixed FY24 CASA Snapshot:** A point-in-time cross-section (`31-Mar-2024`) applied only to events `≥ 2024-07-01`. A future panel study should collect lagged quarterly CASA ratios before every MPC date.
4. **Small-Sample Power:** Post-FY24 OLS includes 15 distinct policy events (`465` bank-event rows). Two-way clustered p-values remain asymptotic approximations.
5. **Educational Research Only:** Nothing in this project constitutes investment advice or trading recommendations.
