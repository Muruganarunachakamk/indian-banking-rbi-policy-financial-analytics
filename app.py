"""Indian Banking & RBI Monetary Policy — Executive Financial Analytics Dashboard.

Built for fast loading (~1.8s cold start, instant cached interactions) and crisp
readability on both mobile phones and desktop PCs with top-level touch navigation
and Power-BI-style horizontal slicers.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.styles import BI_CSS
from dashboard.views import (
    render_appendix_m6,
    render_bank_scorecard,
    render_casa_view,
    render_econometrics,
    render_overview,
    render_powerbi_and_data,
    render_rbi_policy,
    render_sector_comparison,
)
from utils.constants import BANKS, get_bank_metadata_df
from utils.data_loader import download_or_load_prices, load_iima_ff_factors, load_rbi_policy_history
from utils.event_study import run_full_study

st.set_page_config(
    page_title="Indian Banking & RBI Policy Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(BI_CSS, unsafe_allow_html=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_study_pipeline(force_refresh: bool = False):
    rbi_raw = load_rbi_policy_history()
    prices_raw, market_meta = download_or_load_prices(force_refresh=force_refresh)
    ff_raw, ff_info = load_iima_ff_factors(force_refresh=force_refresh)
    active = [b for b in BANKS if b in prices_raw.columns]
    meta_all = get_bank_metadata_df(active)
    results = run_full_study(rbi_raw, prices_raw, meta_all, ff_raw=ff_raw, ff_info=ff_info)
    return results, market_meta


PERIOD_PRESETS = {
    "All (2016–26)": (pd.Timestamp("2016-03-01"), None),
    "Post-FY24": (pd.Timestamp("2024-07-01"), None),
    "2025–26 Cycle": (pd.Timestamp("2025-01-01"), None),
    "2022–23 Hikes": (pd.Timestamp("2022-04-01"), pd.Timestamp("2023-06-30")),
    "COVID 2020": (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31")),
}


def main() -> None:
    refresh_flag = st.session_state.pop("_force_refresh", False)
    with st.spinner("Loading NSE banking dataset..."):
        results, market_meta = load_study_pipeline(force_refresh=refresh_flag)

    min_ts = results.trading_calendar.min()
    max_ts = results.trading_calendar.max()
    latest = results.rbi_raw.sort_values("Date").iloc[-1]

    # Compact crisp executive header (NO oversized dark banner)
    st.markdown(
        f"""
        <div class="exec-header">
            <div class="exec-title-wrap">
                <h1>RBI Monetary Policy &amp; Indian Listed Banks</h1>
                <p>Event-study &amp; econometric research across all 31 NSE scheduled commercial banks vs Nifty 50 (M1–M6)</p>
            </div>
            <div class="exec-meta-strip">
                <span class="meta-chip accent">REPO {latest['Repo_Rate_After']:.2f}% ({latest['Repo_Change_bps']:+.0f} bp)</span>
                <span class="meta-chip">31/31 BANKS</span>
                <span class="meta-chip">{len(results.rbi_raw)} MPC EVENTS</span>
                <span class="meta-chip">AS OF {results.data_cutoff}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Power-BI-style horizontal slicer strip (1-thumb friendly on Phone!)
    s1, s2, s3, s4 = st.columns([1.1, 1.35, 1.2, 0.55])
    with s1:
        sector_choice = st.radio("Sector", ["All", "PSB", "Private"], horizontal=True, key="slicer_sector", label_visibility="collapsed")
    with s2:
        decisions = st.multiselect(
            "Decisions",
            options=["Hike", "Cut", "Hold"],
            default=["Hike", "Cut", "Hold"],
            key="slicer_decisions",
            label_visibility="collapsed",
            placeholder="All Decisions",
        )
    with s3:
        preset = st.selectbox("Period", list(PERIOD_PRESETS.keys()), index=0, key="slicer_period", label_visibility="collapsed")
    with s4:
        if st.button("↻ Refresh", width="stretch", help="Refresh live Yahoo Finance prices"):
            load_study_pipeline.clear()
            st.session_state["_force_refresh"] = True
            st.rerun()

    # Apply slicers
    p_start, p_end = PERIOD_PRESETS[preset]
    start_ts = max(min_ts, p_start)
    end_ts = max_ts if p_end is None else min(max_ts, p_end)
    active_decisions = decisions if decisions else ["Hike", "Cut", "Hold"]

    meta_idx = results.bank_metadata.set_index("Bank")
    filtered_banks = [
        b for b in results.active_banks
        if sector_choice == "All" or meta_idx.at[b, "Sector"] == sector_choice
    ]

    filtered_rbi = results.rbi_raw[
        (results.rbi_raw["Date"] >= start_ts)
        & (results.rbi_raw["Date"] <= end_ts)
        & (results.rbi_raw["Decision"].isin(active_decisions))
    ].copy()

    filtered_car = results.car_df[
        (results.car_df["Event_Date"] >= start_ts)
        & (results.car_df["Event_Date"] <= end_ts)
        & (results.car_df["Decision"].isin(active_decisions))
        & (results.car_df["Bank"].isin(filtered_banks))
    ].copy()

    filtered_prices = results.prices_clean.loc[
        (results.prices_clean.index >= start_ts) & (results.prices_clean.index <= end_ts)
    ].copy()

    # Top horizontal touch-friendly navigation tabs (no collapsed hamburger menu needed on mobile!)
    tabs = st.tabs([
        "Overview",
        "RBI Policy",
        "Bank Scorecard",
        "PSB vs Private",
        "CASA",
        "Econometrics",
        "Power BI & Data",
        "Appendix: M6 Note",
    ])

    with tabs[0]:
        render_overview(results, filtered_car, filtered_rbi, filtered_banks, market_meta)
    with tabs[1]:
        render_rbi_policy(results, filtered_car, filtered_rbi)
    with tabs[2]:
        render_bank_scorecard(results, filtered_car, filtered_prices, filtered_banks)
    with tabs[3]:
        render_sector_comparison(results, filtered_car, filtered_banks)
    with tabs[4]:
        render_casa_view(results, filtered_car, filtered_banks)
    with tabs[5]:
        render_econometrics(results)
    with tabs[6]:
        render_powerbi_and_data(results, market_meta)
    with tabs[7]:
        render_appendix_m6(results)

    st.markdown(
        '<div class="bi-footer">'
        '<span>Indian Banking &amp; RBI Policy Research Platform · Preserved M1–M6 Methodology</span>'
        '<span>Sources: Yahoo Finance &amp; RBI Official Releases · Association ≠ Causation · Not Investment Advice</span>'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
