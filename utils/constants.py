"""Single source of truth for bank universe, RBI policy data, CASA FY24 disclosures, and study constants.

All values preserve the original academic notebook dataset:
- 31 NSE-listed scheduled commercial banks (12 PSBs + 19 Private Sector & Small Finance Banks)
- Nifty 50 (^NSEI) market benchmark
- 63 RBI MPC announcements (2016-10-04 to 2026-12-04)
- Fixed FY24/Q4FY24 CASA snapshot (cutoff: 2024-07-01 for look-ahead-free cross-sectional OLS)
"""

from __future__ import annotations

import pandas as pd

# Exact bank universe & NSE Yahoo Finance ticker mapping (31 unique banks)
BANKS: dict[str, str] = {
    # --- Public-Sector Banks (All 12 NSE-listed PSBs) ---
    "SBI": "SBIN.NS",
    "Bank of Baroda": "BANKBARODA.NS",
    "Punjab National Bank": "PNB.NS",
    "Canara Bank": "CANBK.NS",
    "Union Bank": "UNIONBANK.NS",
    "Bank of India": "BANKINDIA.NS",
    "Indian Bank": "INDIANB.NS",
    "Central Bank of India": "CENTRALBK.NS",
    "Indian Overseas Bank": "IOB.NS",
    "UCO Bank": "UCOBANK.NS",
    "Bank of Maharashtra": "MAHABANK.NS",
    "Punjab & Sind Bank": "PSB.NS",
    # --- Private-Sector & Small Finance Banks (19 NSE-listed banks) ---
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Axis Bank": "AXISBANK.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "IndusInd Bank": "INDUSINDBK.NS",
    "Federal Bank": "FEDERALBNK.NS",
    "Yes Bank": "YESBANK.NS",
    "IDFC First Bank": "IDFCFIRSTB.NS",
    "Bandhan Bank": "BANDHANBNK.NS",
    "RBL Bank": "RBLBANK.NS",
    "IDBI Bank": "IDBI.NS",
    "Karur Vysya Bank": "KARURVYSYA.NS",
    "City Union Bank": "CUB.NS",
    "South Indian Bank": "SOUTHBANK.NS",
    "Karnataka Bank": "KTKBANK.NS",
    "DCB Bank": "DCBBANK.NS",
    "Jammu & Kashmir Bank": "J&KBANK.NS",
    "AU Small Finance Bank": "AUBANK.NS",
    "Equitas Small Finance Bank": "EQUITASBNK.NS",
}

MARKET_TICKER = "^NSEI"
MARKET_LABEL = "Nifty 50"
PRICE_START = "2016-03-01"
CASA_COMMON_CUTOFF = pd.Timestamp("2024-07-01")

# Study window constants (M4 & M5)
EST_START_OFFSET = -130
EST_END_OFFSET = -11
MIN_ESTIMATION_OBS = 120
EVENT_RELATIVE_DAYS = list(range(-10, 11))
PRIMARY_CAR_DAYS = [-1, 0, 1]
ROBUST_CAR_DAYS = [0, 1, 2, 3, 4, 5]
FULL_M5_SCREEN_SPAN = (-1, 5)  # [t-1, t+5] inclusive

# Embedded copy of the original supplied rates-mpc.csv (62 historical records: 2016-10-04 to 2026-10-07).
RBI_CSV_BASE64 = (
    "ZGF0ZSxQb2xpY3kgcmVwbyByYXRlIGFmdGVyIHRoZSBtZWV0aW5nLCJDaGFuZ2UgaW4gdGhlIHJlcG8gcmF0ZSwgYmFzaXMgcG9pbnRzIixTREYgcmF0ZSAodGhlIGZsb29yIGZyb20gQXByaWwgMjAyMiksUmV2ZXJzZSByZXBvIHJhdGUgKHRoZSBmbG9vciB1bnRpbCBBcHJpbCAyMDIyKSxNU0YgcmF0ZSAodGhlIGNlaWxpbmcpCjIwMTYtMTAtMDQsNi4yNSwtMjUsLDUuNzUsNi43NQoyMDE2LTEyLTA3LDYuMjUsMCwsNS43NSw2Ljc1CjIwMTctMDItMDgsNi4yNSwwLCw1Ljc1LDYuNzUKMjAxNy0wNC0wNiw2LjI1LDAsLDYsNi41CjIwMTctMDYtMDcsNi4yNSwwLCw2LDYuNQoyMDE3LTA4LTAyLDYsLTI1LCw1Ljc1LDYuMjUKMjAxNy0xMC0wNCw2LDAsLDUuNzUsNi4yNQoyMDE3LTEyLTA2LDYsMCwsNS43NSw2LjI1CjIwMTgtMDItMDcsNiwwLCw1Ljc1LDYuMjUKMjAxOC0wNC0wNSw2LDAsLDUuNzUsNi4yNQoyMDE4LTA2LTA2LDYuMjUsMjUsLDYsNi41CjIwMTgtMDgtMDEsNi41LDI1LCw2LjI1LDYuNzUKMjAxOC0xMC0wNSw2LjUsMCwsNi4yNSw2Ljc1CjIwMTgtMTItMDUsNi41LDAsLDYuMjUsNi43NQoyMDE5LTAyLTA3LDYuMjUsLTI1LCw2LDYuNQoyMDE5LTA0LTA0LDYsLTI1LCw1Ljc1LDYuMjUKMjAxOS0wNi0wNiw1Ljc1LC0yNSwsNS41LDYKMjAxOS0wOC0wNyw1LjQsLTM1LCw1LjE1LDUuNjUKMjAxOS0xMC0wNCw1LjE1LC0yNSwsNC45LDUuNAoyMDE5LTEyLTA1LDUuMTUsMCwsNC45LDUuNAoyMDIwLTAyLTA2LDUuMTUsMCwsNC45LDUuNAoyMDIwLTAzLTI3LDQuNCwtNzUsLDQsNC42NQoyMDIwLTA1LTIyLDQsLTQwLCwzLjM1LDQuMjUKMjAyMC0wOC0wNiw0LDAsLDMuMzUsNC4yNQoyMDIwLTEwLTA5LDQsMCwsMy4zNSw0LjI1CjIwMjAtMTItMDQsNCwwLCwzLjM1LDQuMjUKMjAyMS0wMi0wNSw0LDAsLDMuMzUsNC4yNQoyMDIxLTA0LTA3LDQsMCwsMy4zNSw0LjI1CjIwMjEtMDYtMDQsNCwwLCwzLjM1LDQuMjUKMjAyMS0wOC0wNiw0LDAsLDMuMzUsNC4yNQoyMDIxLTEwLTA4LDQsMCwsMy4zNSw0LjI1CjIwMjEtMTItMDgsNCwwLCwzLjM1LDQuMjUKMjAyMi0wMi0xMCw0LDAsLDMuMzUsNC4yNQoyMDIyLTA0LTA4LDQsMCwzLjc1LCw0LjI1CjIwMjItMDUtMDQsNC40LDQwLDQuMTUsLDQuNjUKMjAyMi0wNi0wOCw0LjksNTAsNC42NSwsNS4xNQoyMDIyLTA4LTA1LDUuNCw1MCw1LjE1LCw1LjY1CjIwMjItMDktMzAsNS45LDUwLDUuNjUsLDYuMTUKMjAyMi0xMi0wNyw2LjI1LDM1LDYsLDYuNQoyMDIzLTAyLTA4LDYuNSwyNSw2LjI1LCw2Ljc1CjIwMjMtMDQtMDYsNi41LDAsNi4yNSwsNi43NQoyMDIzLTA2LTA4LDYuNSwwLDYuMjUsLDYuNzUKMjAyMy0wOC0xMCw2LjUsMCw2LjI1LCw2Ljc1CjIwMjMtMTAtMDYsNi41LDAsNi4yNSwsNi43NQoyMDIzLTEyLTA4LDYuNSwwLDYuMjUsLDYuNzUKMjAyNC0wMi0wOCw2LjUsMCw2LjI1LCw2Ljc1CjIwMjQtMDQtMDUsNi41LDAsNi4yNSwsNi43NQoyMDI0LTA2LTA3LDYuNSwwLDYuMjUsLDYuNzUKMjAyNC0wOC0wOCw2LjUsMCw2LjI1LCw2Ljc1CjIwMjQtMTAtMDksNi41LDAsNi4yNSwsNi43NQoyMDI0LTEyLTA2LDYuNSwwLDYuMjUsLDYuNzUKMjAyNS0wMi0wNyw2LjI1LC0yNSw2LCw2LjUKMjAyNS0wNC0wOSw2LC0yNSw1Ljc1LCw2LjI1CjIwMjUtMDYtMDYsNS41LC01MCw1LjI1LCw1Ljc1CjIwMjUtMDgtMDYsNS41LDAsNS4yNSwsNS43NQoyMDI1LTEwLTAxLDUuNSwwLDUuMjUsLDUuNzUKMjAyNS0xMi0wNSw1LjI1LC0yNSw1LCw1LjUKMjAyNi0wMi0wNiw1LjI1LDAsNSwsNS41CjIwMjYtMDQtMDgsNS4yNSwwLDUsLDUuNQoyMDI2LTA2LTA1LDUuMjUsMCw1LCw1LjUKMjAyNi0wOC0wNSw1LjI1LDAsNSwsNS41CjIwMjYtMTAtMDcsNS41LDI1LDUuMjUsLDUuNzUK"
)

RBI_HISTORICAL_SOURCE = "https://measure.thisindianlife.today/data/rates-mpc/"
RBI_OFFICIAL_ARCHIVE = "https://www.rbi.org.in/Scripts/Annualpolicy.aspx"
RBI_OCT_2026_RELEASE = "https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid=63742"
RBI_DEC_2026_RELEASE = "https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid=64116"

LATEST_OFFICIAL_RBI_RECORD = {
    "Date": pd.Timestamp("2026-12-04"),
    "Repo_Rate_After": 6.00,
    "Repo_Change_bps": 50,
    "SDF_Rate": 5.75,
    "Reverse_Repo_Rate": float("nan"),
    "MSF_Rate": 6.25,
    "RBI_Source": RBI_DEC_2026_RELEASE,
}

# Policy stance changes explicitly documented in RBI MPC/annual-report histories.
STANCE_CHANGES: dict[str, str] = {
    "2016-10-04": "Accommodative",
    "2017-02-08": "Neutral",
    "2018-10-05": "Calibrated tightening",
    "2019-02-07": "Neutral",
    "2019-06-06": "Accommodative",
    "2022-04-08": "Withdrawal of accommodation",
    "2024-10-09": "Neutral",
    "2025-04-09": "Accommodative",
    "2025-06-06": "Neutral",
    "2026-10-07": "Calibrated tightening",
    "2026-12-04": "Calibrated tightening",
}

# Government of India Union Budget presentation dates (2017–2026)
BUDGET_DATES = pd.to_datetime([
    "2017-02-01", "2018-02-01", "2019-02-01", "2019-07-05",
    "2020-02-01", "2021-02-01", "2022-02-01", "2023-02-01",
    "2024-02-01", "2024-07-23", "2025-02-01", "2026-02-01",
])

NOTABLE_EVENT_DATES = pd.to_datetime([
    "2017-08-02", "2018-06-06", "2020-03-27", "2020-05-22",
    "2022-05-04", "2022-06-08", "2022-08-05", "2022-09-30",
    "2025-02-07", "2025-04-09", "2025-06-06", "2025-12-05",
    "2026-10-07", "2026-12-04",
])

# FY24/Q4FY24 CASA snapshot with verification tier and notes.
# Tuple fields:
# (Bank, Sector, Sub_Category, CASA_Ratio_Pct, CASA_AsOf, Source_Type, CASA_Source, CASA_Source_URL, Audit_Status, Audit_Notes)
CASA_ROWS: list[tuple] = [
    # --- Public-Sector Banks (12) ---
    ("SBI", "PSB", "Public Sector Bank", 41.11, "31-Mar-2024", "Primary", "SBI Q4FY24 press release",
     "https://bank.sbi/documents/17836/39646794/090524-SBI%2BPress%2BRelease%2BQ4FY24.pdf/79201a60-dd3a-73c1-c0de-5a4f33cd7874",
     "Verified (Primary)", "Domestic CASA ratio; absorbed 5 associate banks + BMB w.e.f. 1 Apr 2017."),
    ("Bank of Baroda", "PSB", "Public Sector Bank", 41.30, "31-Mar-2024", "Secondary / Rating",
     "SBI Securities 4QFY25 comparison & CRISIL RR (domestic CASA)",
     "https://www.crisil.com/mnt/winshare/Ratings/RatingList/RatingDocs/BankofBaroda_January%2003_%202025_RR_360423.html",
     "Verified (Rating Agency)", "CRISIL confirms domestic CASA 41.3% as of 31 Mar 2024. Merged Dena & Vijaya Bank (Apr 2019)."),
    ("Punjab National Bank", "PSB", "Public Sector Bank", 41.44, "31-Mar-2024", "Primary", "PNB FY24 Annual Report / AGM speech",
     "https://www.pnbindia.in/downloadprocess.aspx?fid=pdZChbadVuDUQ0q0Huty0g%3D%3D",
     "Retained (Primary URL)", "Merged OBC & United Bank of India w.e.f. 1 Apr 2020; check FY24 domestic vs global basis."),
    ("Canara Bank", "PSB", "Public Sector Bank", 29.90, "31-Mar-2024", "Secondary",
     "SBI Securities 4QFY25 bank comparison (4QFY24 series)",
     "https://www.sbisecurities.in/fileserver/research/reports/Rockstar%20of%204QFY25%20Result.pdf",
     "Cross-checked (Secondary)", "Matches Q4FY24 compilation tables (29.90%). Merged Syndicate Bank w.e.f. 1 Apr 2020."),
    ("Union Bank", "PSB", "Public Sector Bank", 34.20, "31-Mar-2024", "Secondary",
     "SBI Securities 4QFY25 bank comparison (4QFY24 series)",
     "https://www.sbisecurities.in/fileserver/research/reports/Rockstar%20of%204QFY25%20Result.pdf",
     "Retained (Secondary)", "Merged Andhra Bank & Corporation Bank w.e.f. 1 Apr 2020."),
    ("Bank of India", "PSB", "Public Sector Bank", 43.21, "31-Mar-2024", "Primary / Rating",
     "CARE Ratings bank profile, FY24 disclosure",
     "https://bankofindia.co.in/documents/20121/25744421/CAREPR12.pdf",
     "Retained (Rating PDF)", "Hosted on Bank of India IR domain (domestic basis)."),
    ("Indian Bank", "PSB", "Public Sector Bank", 40.80, "31-Mar-2024", "Primary (IR Portal)",
     "Indian Bank Q4FY24 Investor Presentation",
     "https://www.indianbank.in/departments/investor-relations/",
     "Unverified Direct PDF", "Merged Allahabad Bank w.e.f. 1 Apr 2020; portal link only."),
    ("Central Bank of India", "PSB", "Public Sector Bank", 50.02, "31-Mar-2024", "Primary (IR Portal)",
     "Central Bank of India Q4FY24 Financial Results",
     "https://www.centralbankofindia.co.in/en/investor-relations",
     "Verified (Press/PTI)", "Matches PTI FY24 PSB summary (50.02% as of 31 Mar 2024)."),
    ("Indian Overseas Bank", "PSB", "Public Sector Bank", 43.90, "31-Mar-2024", "Primary (IR Portal)",
     "Indian Overseas Bank Q4FY24 Results Filing",
     "https://www.iob.in/Investor_Relations",
     "Unverified Direct PDF", "Portal link only; retained from original notebook."),
    ("UCO Bank", "PSB", "Public Sector Bank", 39.25, "31-Mar-2024", "Primary (IR Portal)",
     "UCO Bank FY24 Analyst Presentation",
     "https://www.ucobank.com/English/investor-relations.aspx",
     "Unverified Direct PDF", "Portal link only; retained from original notebook."),
    ("Bank of Maharashtra", "PSB", "Public Sector Bank", 52.73, "31-Mar-2024", "Primary (IR Portal)",
     "Bank of Maharashtra Q4FY24 Press Release",
     "https://bankofmaharashtra.in/investor-relations",
     "Verified (Press/PTI)", "Highest PSB CASA in FY24; matches PTI summary (52.73% as of 31 Mar 2024)."),
    ("Punjab & Sind Bank", "PSB", "Public Sector Bank", 32.45, "31-Mar-2024", "Primary (IR Portal)",
     "Punjab & Sind Bank Q4FY24 Financial Filing",
     "https://punjabandsindbank.co.in/content/investor-relations",
     "Cross-checked (Minor Diff)", "Secondary compilation shows 32.41% (0.04 pp rounding diff); retained 32.45%."),

    # --- Private-Sector & Small Finance Banks (19) ---
    ("HDFC Bank", "Private", "Private Sector Bank", 38.20, "31-Mar-2024", "Primary",
     "HDFC Bank Q4FY24 Key Parameters PDF & Nirmal Bang review",
     "https://www.hdfc.bank.in/content/dam/hdfcbankpws/in/en/pdf/financial-results/2023-2024/quarter-4/key-parameters-financial-results-for-the-quarter-ended-march-31--2024.pdf",
     "Verified (Primary)", "Merged HDFC Ltd effective 1 Jul 2023 (structural shift in CASA from ~44.4% to 38.2%)."),
    ("ICICI Bank", "Private", "Private Sector Bank", 42.20, "31-Mar-2024", "Secondary / Rating",
     "CARE Ratings ICICI Bank PR & Nirmal Bang Q4FY24 review",
     "https://www.careratings.com/upload/CompanyFiles/PR/202410131042_ICICI_Bank_Limited.pdf",
     "Verified (Rating Agency)", "CARE Ratings confirms 42.2% as of 31 Mar 2024."),
    ("Axis Bank", "Private", "Private Sector Bank", 42.99, "31-Mar-2024", "Primary / Rating",
     "CARE Ratings Axis Bank FY24 disclosure (SEBI filing)",
     "https://www.axisbank.com/docs/default-source/corporate-announcements/material-events-disclosed-under-sebi-%28listing-obligations-and-disclosure-requirements%29-regulations-2015/2023-2024/credit-rating-by-care-ratings%E2%80%9327-09-24.pdf",
     "Verified (Rating Agency)", "Matches CARE filing; secondary table shows 42.98% (0.01 pp diff)."),
    ("Kotak Mahindra Bank", "Private", "Private Sector Bank", 45.50, "31-Mar-2024", "Primary",
     "Kotak Mahindra Bank Q4FY24 press release",
     "https://www.kotak.bank.in/content/dam/Kotak/investor-relation/Financial-Result/QuarterlyReport/FY-2024/q4/PressRelease/Q4FY24_Press-Release.pdf",
     "Verified (Primary)", "Official Q4FY24 release confirms 45.5% as of 31 Mar 2024."),
    ("IndusInd Bank", "Private", "Private Sector Bank", 37.90, "31-Mar-2024", "Primary",
     "IndusInd Bank SEBI Reg 30 Filing (4 Apr 2024) & Nirmal Bang review",
     "https://www.indusind.bank.in/content/dam/indusind-corporate/corporate-announcement/Others/Intimation_under_SEBI_(Listing_Obligations_and_Disclosure_Requirements)_Regulations-2015.pdf",
     "Verified (Primary)", "Primary NSE filing confirms 37.9% (vs 38.5% Q3FY24, 40.1% Q4FY23)."),
    ("Federal Bank", "Private", "Private Sector Bank", 29.40, "31-Mar-2024", "Secondary / Rating",
     "CRISIL RR (31 Dec 2024) & Nirmal Bang Q4FY24 review",
     "https://www.crisil.com/mnt/winshare/Ratings/RatingList/RatingDocs/TheFederalBankLimited_December%2031_%202024_RR_360166.html",
     "Verified (Rating Agency)", "CRISIL confirms standalone CASA 29.4% as of 31 Mar 2024."),
    ("Yes Bank", "Private", "Private Sector Bank", 30.90, "31-Mar-2024", "Primary (IR Portal)",
     "Yes Bank Q4FY24 Investor Presentation",
     "https://www.yesbank.in/about-us/investors-relation",
     "Cross-checked (Minor Diff)", "Provisional Q4 update reported 30.8%; audited presentation 30.9%. March 2020 reconstruction event."),
    ("IDFC First Bank", "Private", "Private Sector Bank", 47.20, "31-Mar-2024", "Primary (IR Portal)",
     "IDFC First Bank Q4FY24 Investor Presentation",
     "https://www.idfcfirstbank.com/investors",
     "Cross-checked (Minor Diff)", "Secondary compilation shows 47.24% (0.04 pp rounding diff). Merged Capital First Dec 2018."),
    ("Bandhan Bank", "Private", "Private Sector Bank", 37.10, "31-Mar-2024", "Primary (IR Portal)",
     "Bandhan Bank Q4FY24 Earnings Release",
     "https://bandhanbank.com/investor-relations",
     "Unverified Direct PDF", "Listed Mar 2018 (post-2016 IPO). Portal link only."),
    ("RBL Bank", "Private", "Private Sector Bank", 35.20, "31-Mar-2024", "Primary (IR Portal)",
     "RBL Bank Q4FY24 Investor Presentation",
     "https://ir.rblbank.com/",
     "Unverified Direct PDF", "Listed Aug 2016. Portal link only."),
    ("IDBI Bank", "Private", "Private Sector Bank", 50.43, "31-Mar-2024", "Primary",
     "IDBI Bank Annual Report 2023-24",
     "https://www.idbi.bank.in/pdf/annualreport/IDBI-Bank-Annual-Report-2023-24.pdf",
     "Verified (Primary)", "RBI reclassified PSB -> Private w.e.f. 21 Jan 2019 (PR2194_14032019) post LIC 51% stake."),
    ("Karur Vysya Bank", "Private", "Private Sector Bank", 30.40, "31-Mar-2024", "Primary (IR Portal)",
     "Karur Vysya Bank Q4FY24 Investor Presentation",
     "https://www.kvb.co.in/investor-corner/",
     "Unverified Direct PDF", "Portal link only; retained from original notebook."),
    ("City Union Bank", "Private", "Private Sector Bank", 30.60, "31-Mar-2024", "Primary (IR Portal)",
     "City Union Bank Q4FY24 Investor Presentation",
     "https://www.cityunionbank.com/investor-relations",
     "Unverified Direct PDF", "Portal link only; retained from original notebook."),
    ("South Indian Bank", "Private", "Private Sector Bank", 32.06, "31-Mar-2024", "Primary (IR Portal)",
     "South Indian Bank Q4FY24 Results Filing",
     "https://www.southindianbank.com/investors",
     "Unverified Direct PDF", "Portal link only; retained from original notebook."),
    ("Karnataka Bank", "Private", "Private Sector Bank", 31.97, "31-Mar-2024", "Primary (IR Portal)",
     "Karnataka Bank Q4FY24 Results Filing",
     "https://karnatakabank.com/investor-portal",
     "Unverified Direct PDF", "Portal link only; retained from original notebook."),
    ("DCB Bank", "Private", "Private Sector Bank", 26.02, "31-Mar-2024", "Primary (IR Portal)",
     "DCB Bank Q4FY24 Investor Presentation",
     "https://www.dcbbank.com/investor-relations",
     "Cross-checked (Secondary)", "Matches Q4FY24 compilation tables (26.02%)."),
    ("Jammu & Kashmir Bank", "Private", "Private Sector Bank", 50.51, "31-Mar-2024", "Primary",
     "J&K Bank Q4FY24 Results Conference Call Transcript",
     "https://blinkx.in/CompaniesDir/Companies/J&KBANK/CONCALL/TRANSCRIPT/J&KBANK_concall_transcript_May_2024.pdf",
     "Verified (Primary)", "Private-sector SCB per RBI classification (J&K UT Govt majority shareholder)."),
    ("AU Small Finance Bank", "Private", "Small Finance Bank", 33.40, "31-Mar-2024", "Primary (IR Portal)",
     "AU SFB Q4FY24 Investor Presentation",
     "https://www.aubank.in/investors",
     "Unverified Direct PDF", "Listed Jul 2017. Fincare SFB merger completed Apr 2024."),
    ("Equitas Small Finance Bank", "Private", "Small Finance Bank", 32.00, "31-Mar-2024", "Primary (IR Portal)",
     "Equitas SFB Q4FY24 Investor Presentation",
     "https://ir.equitasbank.com/",
     "Unverified Direct PDF", "Listed Nov 2020 (post-2016 IPO). Portal link only."),
]

# IIM Ahmedabad Indian Fama-French & Momentum Factor Library (Daily, Survivorship-Bias Adjusted)
IIMA_FF_DAILY_URLS = [
    "https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/DATA/2026-03_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv",
    "https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/DATA/2025-12_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv",
    "https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/DATA/2025-09_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv",
]


def get_bank_metadata_df(active_banks: list[str] | None = None) -> pd.DataFrame:
    """Return structured metadata DataFrame for the 31 NSE-listed banks."""
    df = pd.DataFrame(
        CASA_ROWS,
        columns=[
            "Bank",
            "Sector",
            "Sub_Category",
            "CASA_Ratio_Pct",
            "CASA_AsOf",
            "Source_Type",
            "CASA_Source",
            "CASA_Source_URL",
            "Audit_Status",
            "Audit_Notes",
        ],
    )
    df["Ticker"] = df["Bank"].map(BANKS)
    df["Is_PSB"] = (df["Sector"] == "PSB").astype(int)
    if active_banks is not None:
        df["Price_Status"] = df["Bank"].apply(lambda b: "Active" if b in active_banks else "Unavailable")
    else:
        df["Price_Status"] = "Pending"
    return df
