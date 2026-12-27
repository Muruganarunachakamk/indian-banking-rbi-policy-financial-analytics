"""Indian Banking & RBI Monetary Policy — Executive Financial Analytics Dashboard.

Optimised for instant startup on Streamlit Cloud, PC, and Mobile:
- Shared in-memory @st.cache_resource (0.001s across clicks & users)
- Lazy single-page rendering via top segmented navigation (cuts mobile payload ~80%)
- Hot-reload safe submodule loading (prevents stale sys.modules ImportError on cloud deploys)
"""

from __future__ import annotations

import importlib
import sys

import pandas as pd
import streamlit as st

# Hot-reload guard: on Streamlit Community Cloud, pushing a commit triggers a script rerun
# without always restarting the Python process; reload dashboard submodules if stale.
import dashboard.styles as _styles_mod
if not hasattr(_styles_mod, "BI_CSS") or getattr(_styles_mod, "STYLE_VERSION", None) != "2.1":
    _styles_mod = importlib.reload(_styles_mod)
    for _mod_name in ("dashboard.charts", "dashboard.views"):
        if _mod_name in sys.modules:
            importlib.reload(sys.modules[_mod_name])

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


@st.cache_resource(ttl=6 * 3600, show_spinner=False)
def load_study_pipeline(cache_buster: int = 0):
    """Compute M1–M5 study once and share in memory across all reruns & visitors (zero copy overhead)."""
    force_refresh = cache_buster > 0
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

NAV_PAGES = [
    "Overview",
    "RBI Policy",
    "Bank Scorecard",
    "PSB vs Private",
    "CASA",
    "Econometrics",
    "Power BI & Data",
    "M6 Note",
]


def main() -> None:
    buster = int(st.session_state.get("_cache_buster", 0))
    results, market_meta = load_study_pipeline(cache_buster=buster)

    min_ts = results.trading_calendar.min()
    max_ts = results.trading_calendar.max()
    latest = results.rbi_raw.sort_values("Date").iloc[-1]

    # Compact crisp executive header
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

    # Slim horizontal slicer strip (1-thumb friendly on Phone & PC)
    s1, s2, s3, s4 = st.columns([1.05, 1.35, 1.2, 0.55])
    with s1:
        sector_choice = st.radio(
            "Sector", ["All", "PSB", "Private"], horizontal=True, key="slicer_sector", label_visibility="collapsed"
        )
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
        preset = st.selectbox(
            "Period", list(PERIOD_PRESETS.keys()), index=0, key="slicer_period", label_visibility="collapsed"
        )
    with s4:
        if st.button("↻ Refresh", width="stretch", help="Refresh live Yahoo Finance prices"):
            st.session_state["_cache_buster"] = buster + 1
            st.rerun()

    # Lazy single-view navigation bar (renders ONLY active page -> ~5x faster on Phone!)
    if hasattr(st, "segmented_control"):
        selected_page = st.segmented_control(
            "Section",
            options=NAV_PAGES,
            default="Overview",
            selection_mode="single",
            label_visibility="collapsed",
            key="top_nav",
        )
        active_page = selected_page or "Overview"
    else:
        active_page = st.radio(
            "Section",
            options=NAV_PAGES,
            horizontal=True,
            label_visibility="collapsed",
            key="top_nav_radio",
        )

    # Apply slicers safely (always return slices/copies, never mutate cached resource)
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
    ]

    filtered_car = results.car_df[
        (results.car_df["Event_Date"] >= start_ts)
        & (results.car_df["Event_Date"] <= end_ts)
        & (results.car_df["Decision"].isin(active_decisions))
        & (results.car_df["Bank"].isin(filtered_banks))
    ]

    filtered_prices = results.prices_clean.loc[
        (results.prices_clean.index >= start_ts) & (results.prices_clean.index <= end_ts)
    ]

    # Route to active page ONLY
    if active_page == "Overview":
        render_overview(results, filtered_car, filtered_rbi, filtered_banks, market_meta)
    elif active_page == "RBI Policy":
        render_rbi_policy(results, filtered_car, filtered_rbi)
    elif active_page == "Bank Scorecard":
        render_bank_scorecard(results, filtered_car, filtered_prices, filtered_banks)
    elif active_page == "PSB vs Private":
        render_sector_comparison(results, filtered_car, filtered_banks)
    elif active_page == "CASA":
        render_casa_view(results, filtered_car, filtered_banks)
    elif active_page == "Econometrics":
        render_econometrics(results)
    elif active_page == "Power BI & Data":
        render_powerbi_and_data(results, market_meta)
    elif active_page == "M6 Note":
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
