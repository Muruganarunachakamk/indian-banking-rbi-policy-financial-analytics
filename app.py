"""Interactive Streamlit Financial Analytics Terminal — RBI Monetary Policy Impact on Indian Listed Banks."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.styles import TERMINAL_CSS
from dashboard.views import (
    render_ai_treasury_desk,
    render_bank_comparison,
    render_casa_analysis,
    render_data_and_sources,
    render_executive_overview,
    render_public_vs_private,
    render_rbi_policy_analysis,
    render_statistical_research,
)
from utils.constants import BANKS, get_bank_metadata_df
from utils.data_loader import download_or_load_prices, load_iima_ff_factors, load_rbi_policy_history
from utils.event_study import run_full_study

st.set_page_config(
    page_title="Indian Banking & RBI Monetary Policy Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(TERMINAL_CSS, unsafe_allow_html=True)


@st.cache_data(ttl=6 * 3600, show_spinner="Loading market data & running M1–M5 event study...")
def load_study_pipeline(force_refresh: bool = False):
    rbi_raw = load_rbi_policy_history()
    prices_raw, market_meta = download_or_load_prices(force_refresh=force_refresh)
    ff_raw, ff_info = load_iima_ff_factors(force_refresh=force_refresh)
    active = [b for b in BANKS if b in prices_raw.columns]
    meta_all = get_bank_metadata_df(active)
    results = run_full_study(rbi_raw, prices_raw, meta_all, ff_raw=ff_raw, ff_info=ff_info)
    return results, market_meta


def _reset_filters(min_dt, max_dt, active_banks):
    st.session_state["flt_sector"] = "All Banks"
    st.session_state["flt_decisions"] = ["Hike", "Cut", "Hold"]
    st.session_state["flt_date_range"] = (min_dt, max_dt)
    st.session_state["flt_banks"] = active_banks


def main() -> None:
    # Sidebar header
    with st.sidebar:
        st.markdown("### 📊 RBI Policy Analytics")
        st.caption("Indian Listed Banking Terminal · M1–M6")
        st.markdown("---")
        refresh = st.button("↻ Refresh Live Market Data", width="stretch")

    try:
        results, market_meta = load_study_pipeline(force_refresh=refresh)
    except Exception as exc:
        st.error(f"Could not initialize study pipeline: {exc}")
        st.stop()

    min_dt = results.trading_calendar.min().date()
    max_dt = results.trading_calendar.max().date()
    active_banks = results.active_banks

    # Initialize filter state
    st.session_state.setdefault("flt_sector", "All Banks")
    st.session_state.setdefault("flt_decisions", ["Hike", "Cut", "Hold"])
    st.session_state.setdefault("flt_date_range", (min_dt, max_dt))
    st.session_state.setdefault("flt_banks", active_banks)

    with st.sidebar:
        page = st.radio(
            "Navigation",
            [
                "A. Executive Overview",
                "B. RBI Policy Analysis",
                "C. Bank Comparison",
                "D. Public vs Private",
                "E. CASA Analysis",
                "F. Statistical Research",
                "G. AI Treasury Desk",
                "H. Data & Sources",
            ],
            index=0,
        )
        st.markdown("---")
        st.markdown("**Global Filters**")

        sector_filter = st.radio("Bank Sector", ["All Banks", "PSB", "Private"], key="flt_sector", horizontal=False)
        decision_filter = st.multiselect(
            "RBI Policy Decision",
            options=["Hike", "Cut", "Hold"],
            key="flt_decisions",
        )
        date_range = st.date_input(
            "Date Range",
            min_value=min_dt,
            max_value=max_dt,
            key="flt_date_range",
        )

        # Allowed banks given sector filter
        meta_idx = results.bank_metadata.set_index("Bank")
        sector_allowed = [
            b for b in active_banks
            if sector_filter == "All Banks" or meta_idx.at[b, "Sector"] == sector_filter
        ]
        selected_banks_ui = st.multiselect(
            "Filter Specific Banks (optional)",
            options=sector_allowed,
            default=[b for b in st.session_state["flt_banks"] if b in sector_allowed] or sector_allowed,
            key="flt_banks_picker",
        )
        if st.button("Reset Filters", width="stretch"):
            _reset_filters(min_dt, max_dt, active_banks)
            st.rerun()

        st.markdown("---")
        st.caption(
            f"Data cut-off: **{results.data_cutoff}**  \n"
            f"Universe: **{len(BANKS)} NSE banks** ({len(active_banks)} active)  \n"
            f"Benchmark: **Nifty 50 (`^NSEI`)**"
        )

    # Apply global filters safely
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_d, end_d = pd.Timestamp(min_dt), pd.Timestamp(max_dt)

    active_decisions = decision_filter if decision_filter else ["Hike", "Cut", "Hold"]
    filtered_banks = [b for b in selected_banks_ui if b in sector_allowed] or sector_allowed

    filtered_rbi = results.rbi_raw[
        (results.rbi_raw["Date"] >= start_d)
        & (results.rbi_raw["Date"] <= end_d)
        & (results.rbi_raw["Decision"].isin(active_decisions))
    ].copy()

    filtered_car = results.car_df[
        (results.car_df["Event_Date"] >= start_d)
        & (results.car_df["Event_Date"] <= end_d)
        & (results.car_df["Decision"].isin(active_decisions))
        & (results.car_df["Bank"].isin(filtered_banks))
    ].copy()

    filtered_prices = results.prices_clean.loc[
        (results.prices_clean.index >= start_d) & (results.prices_clean.index <= end_d)
    ].copy()
    filtered_returns = results.returns.loc[
        (results.returns.index >= start_d) & (results.returns.index <= end_d)
    ].copy()

    # Hero Terminal Header
    latest = results.rbi_raw.sort_values("Date").iloc[-1]
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-eyebrow">INDIAN BANKING EQUITY RESEARCH · EVENT STUDY &amp; ECONOMETRICS</div>
            <div class="hero-title">RBI Monetary Policy Impact on Indian Listed Banks</div>
            <div class="hero-subtitle">
                Evaluating abnormal equity reactions across all 31 NSE-listed scheduled commercial banks
                (12 PSBs &amp; 19 Private/Small Finance Banks) benchmarked against Nifty 50 using the preserved M1–M6 framework.
            </div>
            <div class="badge-row">
                <span class="term-badge term-badge-teal">LIVE CUT-OFF: {results.data_cutoff}</span>
                <span class="term-badge">REPO: {latest['Repo_Rate_After']:.2f}% ({latest['Repo_Change_bps']:+.0f} bps)</span>
                <span class="term-badge">ACTIVE BANKS: {len(active_banks)}/{len(BANKS)}</span>
                <span class="term-badge">EVENTS: {len(results.rbi_raw)} MPC</span>
                <span class="term-badge">WINDOW: [−130, −11] (120 SESSIONS)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if page.startswith("A."):
        render_executive_overview(results, filtered_car, filtered_rbi, filtered_banks, market_meta)
    elif page.startswith("B."):
        render_rbi_policy_analysis(results, filtered_car, filtered_rbi, filtered_banks)
    elif page.startswith("C."):
        render_bank_comparison(results, filtered_car, filtered_prices, filtered_returns, filtered_banks)
    elif page.startswith("D."):
        render_public_vs_private(results, filtered_car, filtered_banks)
    elif page.startswith("E."):
        render_casa_analysis(results, filtered_car, filtered_banks)
    elif page.startswith("F."):
        render_statistical_research(results)
    elif page.startswith("G."):
        render_ai_treasury_desk(results)
    elif page.startswith("H."):
        render_data_and_sources(results, market_meta)

    st.markdown(
        f"""
        <div class="terminal-footer">
            <span>Financial Analytics Research Platform · Preserved M1–M6 Academic Methodology</span>
            <span>Data: Yahoo Finance (<code>yfinance</code>) &amp; RBI Official Disclosures · Not Investment Advice</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
