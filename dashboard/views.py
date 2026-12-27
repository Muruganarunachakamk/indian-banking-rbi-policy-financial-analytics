"""Executive BI page views built for crisp readability on both Phone and PC.

Removes generic AI-dashboard framing in favor of clear-cut Power-BI-style scorecards,
event-reaction heatmaps, risk-vs-reaction quadrants, and mobile-safe Plotly charts.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from dashboard.charts import (
    chart_aar_lines,
    chart_bank_car_bar,
    chart_car_by_decision,
    chart_casa_bar,
    chart_casa_vs_car,
    chart_cumulative_bps,
    chart_decision_donut,
    chart_event_impact_heatmap,
    chart_normalized_prices,
    chart_psb_private_spread,
    chart_repo_rate_history,
    chart_residuals_vs_fitted,
    chart_risk_reaction_quadrant,
    chart_sector_grouped,
)
from dashboard.styles import MOBILE_SAFE_CONFIG
from utils.ai_desk import build_fact_pack, evaluate_human_signoff, generate_gemini_note
from utils.constants import BANKS, CASA_COMMON_CUTOFF, MARKET_LABEL, RBI_DEC_2026_RELEASE, RBI_HISTORICAL_SOURCE
from utils.event_study import StudyResults, compute_aar_summary, compute_decision_ttests

POWERBI_DIR = Path(__file__).resolve().parent.parent / "powerbi"


def _kpi_grid(tiles: list[tuple[str, str, str, str]]) -> None:
    """Render responsive CSS grid: 4 columns on PC, crisp 2x2 grid on Phone."""
    inner = "".join(
        f'<div class="kpi-tile {accent}">'
        f'<div class="kpi-lbl">{lbl}</div>'
        f'<div class="kpi-val">{val}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>'
        for lbl, val, sub, accent in tiles
    )
    st.markdown(f'<div class="kpi-grid">{inner}</div>', unsafe_allow_html=True)


def _sec_head(title: str, desc: str) -> None:
    st.markdown(f'<div class="sec-title">{title}</div><div class="sec-desc">{desc}</div>', unsafe_allow_html=True)


def _insight(text: str, caution: bool = False) -> None:
    cls = "caution-bar" if caution else "insight-bar"
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def _plot(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=MOBILE_SAFE_CONFIG, key=key)


def _compact_ttest_df(car_df: pd.DataFrame) -> pd.DataFrame:
    """Mobile-friendly compact one-sample t-test summary table."""
    _, ttbl = compute_decision_ttests(car_df)
    if ttbl.empty:
        return ttbl
    return pd.DataFrame({
        "Decision": ttbl["Decision"],
        "n": ttbl["N_Events"],
        "Mean": ttbl["Mean_CAR_pct"].map(lambda v: f"{v:+.2f}%" if pd.notna(v) else "—"),
        "Med": ttbl["Median_CAR_pct"].map(lambda v: f"{v:+.2f}%" if pd.notna(v) else "—"),
        "t": ttbl["t_stat_vs_zero"].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "—"),
        "p": ttbl["p_value_two_sided"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "—"),
    })


def _build_bank_scorecard(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_prices: pd.DataFrame,
    filtered_banks: list[str],
) -> pd.DataFrame:
    """Power-BI-style bank scorecard with inline sparklines, CASA progress bar, Beta & CAR."""
    meta_idx = results.bank_metadata.set_index("Bank")
    rows = []
    for bank in filtered_banks:
        b_car = filtered_car[filtered_car["Bank"] == bank]
        s_price = filtered_prices[bank].dropna() if bank in filtered_prices.columns else pd.Series(dtype=float)
        # Compact ~60-point sparkline sampled evenly from filtered range
        if len(s_price) >= 2:
            idx = np.linspace(0, len(s_price) - 1, min(48, len(s_price)), dtype=int)
            spark = [float(v) for v in s_price.iloc[idx].to_numpy()]
            chg_pct = float((s_price.iloc[-1] / s_price.iloc[0] - 1.0) * 100.0)
            last_px = float(s_price.iloc[-1])
        else:
            spark, chg_pct, last_px = [], float("nan"), float("nan")

        rows.append({
            "Bank": bank,
            "Sector": str(meta_idx.at[bank, "Sector"]),
            "Last ₹": last_px,
            "Trend": spark,
            "Return %": chg_pct,
            "Avg CAR %": float(b_car["CAR_m11"].mean() * 100.0) if not b_car.empty and b_car["CAR_m11"].notna().any() else float("nan"),
            "Beta": float(b_car["Beta_Market_Model"].mean()) if not b_car.empty and b_car["Beta_Market_Model"].notna().any() else float("nan"),
            "CASA %": float(meta_idx.at[bank, "CASA_Ratio_Pct"]),
            "Events": int(b_car["Event_Date"].nunique()) if not b_car.empty else 0,
        })
    return pd.DataFrame(rows).sort_values("Avg CAR %", ascending=False, na_position="last")


def render_overview(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_rbi: pd.DataFrame,
    filtered_banks: list[str],
    meta: dict[str, Any],
) -> None:
    latest = results.rbi_raw.sort_values("Date").iloc[-1]
    mean_car = float(filtered_car["CAR_m11"].mean() * 100.0) if not filtered_car.empty and filtered_car["CAR_m11"].notna().any() else float("nan")
    n_ev = int(filtered_car["Event_Date"].nunique()) if not filtered_car.empty else 0
    psb_n = int(results.bank_metadata[results.bank_metadata["Bank"].isin(filtered_banks)]["Is_PSB"].sum()) if filtered_banks else 0
    priv_n = len(filtered_banks) - psb_n

    _kpi_grid([
        ("Active Banks", f"{len(filtered_banks)}/{len(BANKS)}", f"{psb_n} PSB · {priv_n} Private/SFB", ""),
        ("RBI Repo Rate", f"{latest['Repo_Rate_After']:.2f}%", f"{latest['Date'].strftime('%d %b %y')} ({latest['Repo_Change_bps']:+.0f} bp)", "red"),
        ("Mean CAR[−1,+1]", f"{mean_car:+.2f}%" if np.isfinite(mean_car) else "—", f"{len(filtered_car):,} obs · {n_ev} events", "teal" if np.isfinite(mean_car) and mean_car >= 0 else "red"),
        ("OLS R² (Post-FY24)", f"{results.ols_model.rsquared:.4f}", f"Repo p={float(np.asarray(results.ols_hc1.pvalues)[1]):.3f} (HC1)", "blue"),
    ])

    _insight(
        "<strong>Clear Takeaway:</strong> Across all 31 NSE banks and 63 MPC announcements, average 3-day abnormal returns "
        "around Hikes, Cuts, and Holds are <strong>statistically indistinguishable from zero</strong> (all p &gt; 0.50). "
        "On the full universe, announced repo-rate changes show near-zero explanatory power (R² = 0.0002, HC1 p = 0.925). "
        "<em>Statistical association is not causation; actual repo changes differ from market surprises.</em>"
    )

    col1, col2 = st.columns([1.65, 1])
    with col1:
        _plot(chart_repo_rate_history(filtered_rbi), key="bi_chart_1")
    with col2:
        _plot(chart_decision_donut(filtered_rbi), key="bi_chart_2")

    col_a, col_b = st.columns([1.3, 1])
    with col_a:
        _sec_head("Event Reaction Matrix (Unique View)", "Latest 12 filtered MPC decisions across active banks. Teal = outperformance vs Nifty 50, Red = lag.")
        _plot(chart_event_impact_heatmap(filtered_car, max_events=12, col="CAR_m11"), key="bi_chart_3")
    with col_b:
        _sec_head("Decision t-Test (H₀: Mean CAR = 0)", "Bank CARs averaged within each event first to avoid double-counting.")
        st.dataframe(_compact_ttest_df(filtered_car), width="stretch", hide_index=True)

        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Export Filtered CSV",
                data=filtered_car.to_csv(index=False).encode("utf-8"),
                file_name="filtered_rbi_bank_cars.csv",
                mime="text/csv",
                width="stretch",
            )
        with d2:
            summary_txt = (
                f"Indian Banking & RBI Policy Study\n"
                f"Data Cutoff: {results.data_cutoff}\n"
                f"Filtered Banks: {len(filtered_banks)} | Events: {n_ev} | Obs: {len(filtered_car)}\n"
                f"Mean CAR[-1,+1]: {mean_car:+.4f}%\n"
                f"OLS R2 (post-2024-07-01): {results.ols_model.rsquared:.4f}\n"
            )
            st.download_button(
                "Export Summary",
                data=summary_txt.encode("utf-8"),
                file_name="summary.txt",
                mime="text/plain",
                width="stretch",
            )


def render_rbi_policy(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_rbi: pd.DataFrame,
) -> None:
    _sec_head("RBI Monetary Policy Cycles & Abnormal Returns", "Historical repo rate steps, cumulative moves, AAR[−10,+10] paths, and CAR window distributions.")

    c1, c2 = st.columns([1.45, 1])
    with c1:
        _plot(chart_repo_rate_history(filtered_rbi), key="bi_chart_4")
    with c2:
        _plot(chart_cumulative_bps(filtered_rbi), key="bi_chart_5")

    # AAR filtered dynamically
    if not filtered_car.empty and not results.abnormal_returns_df.empty:
        pairs = filtered_car[["Event_Date", "Bank"]].drop_duplicates()
        aar_filt = compute_aar_summary(
            results.abnormal_returns_df.merge(pairs, on=["Event_Date", "Bank"], how="inner"),
            filtered_car,
        )
    else:
        aar_filt = pd.DataFrame(columns=["Decision", "Relative_Day", "AAR", "N_Events"])

    c3, c4 = st.columns([1.3, 1])
    with c3:
        _plot(chart_aar_lines(aar_filt), key="bi_chart_6")
    with c4:
        win = st.radio("CAR Window", ["CAR[−1,+1]", "CAR[0,+5]"], horizontal=True, key="rbi_win_pick")
        wcol = "CAR_m11" if win == "CAR[−1,+1]" else "CAR_05"
        ev_tbl = (
            filtered_car.dropna(subset=[wcol])
            .groupby(["Event_Date", "Decision"], as_index=False)
            .agg(CAR_m11=("CAR_m11", "mean"), CAR_05=("CAR_05", "mean"))
        )
        _plot(chart_car_by_decision(ev_tbl, col=wcol, title=f"Event-Level {win} Spread"), key="bi_chart_7")

    with st.expander("Notable Historical & 2025–26 MPC Dates"):
        nt = results.specific_events_table.copy()
        nt = nt[nt["Event_Date"].isin(filtered_rbi["Date"])]
        if not nt.empty:
            disp = pd.DataFrame({
                "Date": nt["Event_Date"].dt.strftime("%Y-%m-%d"),
                "Move": nt["Decision"] + " (" + nt["Repo_Change_bps"].map(lambda x: f"{x:+.0f}") + ")",
                "Repo %": nt["Repo_Rate_After"].map(lambda x: f"{x:.2f}%"),
                "CAR[−1,+1]": nt["Mean_CAR_m11_pct"].map(lambda x: f"{x:+.2f}%"),
                "CAR[0,+5]": nt["Mean_CAR_05_pct"].map(lambda x: f"{x:+.2f}%"),
            })
            st.dataframe(disp, width="stretch", hide_index=True)

    with st.expander("Complete Filtered MPC Log"):
        r_disp = pd.DataFrame({
            "Date": filtered_rbi["Date"].dt.strftime("%Y-%m-%d"),
            "Decision": filtered_rbi["Decision"],
            "bps": filtered_rbi["Repo_Change_bps"].astype(int),
            "Repo %": filtered_rbi["Repo_Rate_After"].round(2),
            "Stance": filtered_rbi["Policy_Stance"],
        })
        st.dataframe(r_disp, width="stretch", hide_index=True)


def render_bank_scorecard(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_prices: pd.DataFrame,
    filtered_banks: list[str],
) -> None:
    _sec_head("Interactive Bank Scorecard (Power BI Grid)", "Inline 1-period trend sparklines, FY24 CASA bars, Market Beta, and policy CAR across all 31 banks.")

    scorecard = _build_bank_scorecard(results, filtered_car, filtered_prices, filtered_banks)
    st.dataframe(
        scorecard,
        column_config={
            "Last ₹": st.column_config.NumberColumn("Last ₹", format="₹%.1f"),
            "Trend": st.column_config.LineChartColumn("Price Trend"),
            "Return %": st.column_config.NumberColumn("Period %", format="%+.1f%%"),
            "Avg CAR %": st.column_config.NumberColumn("CAR[−1,+1]", format="%+.2f%%"),
            "Beta": st.column_config.NumberColumn("Beta (β)", format="%.2f"),
            "CASA %": st.column_config.ProgressColumn("FY24 CASA", min_value=0, max_value=60, format="%.1f%%"),
            "Events": st.column_config.NumberColumn("Events", format="%d"),
        },
        width="stretch",
        hide_index=True,
        height=410,
    )

    _sec_head("Compare Selected Banks vs Nifty 50", "Pick any combination from the searchable dropdown.")
    defaults = [b for b in ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Mahindra Bank"] if b in filtered_banks] or filtered_banks[:5]
    picked = st.multiselect("Banks to compare", options=filtered_banks, default=defaults, key="sc_compare_banks")
    if picked:
        cols = picked + ([MARKET_LABEL] if MARKET_LABEL in filtered_prices.columns else [])
        c1, c2 = st.columns([1.45, 1])
        with c1:
            _plot(chart_normalized_prices(filtered_prices, cols), key="bi_chart_8")
        with c2:
            sub_car = filtered_car[filtered_car["Bank"].isin(picked)]
            _plot(chart_bank_car_bar(sub_car, col="CAR_m11", title="Selected Mean CAR[−1,+1] (%)"), key="bi_chart_9")


def render_sector_comparison(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_banks: list[str],
) -> None:
    _sec_head("Public vs Private Sector Banks", "Side-by-side policy reaction, Beta sensitivity, and event-level spread.")

    meta_sub = results.bank_metadata[results.bank_metadata["Bank"].isin(filtered_banks)]
    psb = filtered_car[filtered_car["Sector"] == "PSB"]
    priv = filtered_car[filtered_car["Sector"] == "Private"]

    _kpi_grid([
        ("PSB Avg CAR[−1,+1]", f"{psb['CAR_m11'].mean()*100:+.2f}%" if not psb.empty else "—", f"{len(psb):,} bank-events", ""),
        ("Private Avg CAR[−1,+1]", f"{priv['CAR_m11'].mean()*100:+.2f}%" if not priv.empty else "—", f"{len(priv):,} bank-events", "teal"),
        ("PSB Avg Beta", f"{psb['Beta_Market_Model'].mean():.2f}" if not psb.empty else "—", "Higher market sensitivity", "blue"),
        ("Private Avg Beta", f"{priv['Beta_Market_Model'].mean():.2f}" if not priv.empty else "—", f"CASA {meta_sub[meta_sub['Sector']=='Private']['CASA_Ratio_Pct'].mean():.1f}% avg", "amber"),
    ])

    _insight(
        "<strong>Classification Note:</strong> IDBI Bank is classified as <strong>Private</strong> per RBI's 21 Jan 2019 reclassification (LIC stake); "
        "Jammu &amp; Kashmir Bank is classified as a <strong>Private Sector SCB</strong> per RBI taxonomy."
    )

    c1, c2 = st.columns(2)
    with c1:
        _plot(chart_sector_grouped(filtered_car), key="bi_chart_10")
    with c2:
        _plot(chart_psb_private_spread(filtered_car), key="bi_chart_11")

    _plot(chart_risk_reaction_quadrant(filtered_car), key="bi_chart_12")


def render_casa_view(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_banks: list[str],
) -> None:
    _sec_head("CASA Ratio Analysis (Fixed FY24 Snapshot)", "Point-in-time low-cost deposit share as of 31 March 2024 — not a quarterly time series.")
    _insight(
        "<strong>Look-Ahead Safeguard:</strong> FY24 CASA ratios are paired strictly with RBI announcements on or after "
        "<strong>1 July 2024</strong> inside the cross-sectional OLS model.",
        caution=True,
    )

    meta_sub = results.bank_metadata[results.bank_metadata["Bank"].isin(filtered_banks)].copy()
    c1, c2 = st.columns([1.05, 1.15])
    with c1:
        _plot(chart_casa_bar(meta_sub), key="bi_chart_13")
    with c2:
        scope = st.radio("Scatter Sample", ["Post-FY24 (≥ Jul 2024)", "All Filtered Events"], horizontal=True, key="casa_scope")
        sc_df = filtered_car[filtered_car["Event_Date"] >= CASA_COMMON_CUTOFF] if "Post-FY24" in scope else filtered_car
        if not sc_df.empty:
            _plot(chart_casa_vs_car(sc_df), key="bi_chart_14")
        else:
            st.info("No post-2024-07-01 events inside current date filter.")

    with st.expander("Source Tier & Disclosure Audit Table (All Filtered Banks)"):
        tbl = meta_sub[["Bank", "Sector", "CASA_Ratio_Pct", "Source_Type", "Audit_Status", "CASA_Source_URL"]].sort_values(
            "CASA_Ratio_Pct", ascending=False
        )
        st.dataframe(
            tbl,
            column_config={
                "CASA_Ratio_Pct": st.column_config.NumberColumn("CASA %", format="%.2f%%"),
                "CASA_Source_URL": st.column_config.LinkColumn("Disclosure", display_text="Link"),
            },
            width="stretch",
            hide_index=True,
        )


def render_econometrics(results: StudyResults) -> None:
    _sec_head("Econometric Results & Diagnostics (M4–M5)", "120-session Market Model [−130, −11] · Cross-Sectional OLS · HC1 · VIF · Holdout · Two-Way Clustering · Fama–French 3F/4F.")

    hr2 = float(results.holdout_result["Holdout_R2"].iloc[0]) if "Holdout_R2" in results.holdout_result.columns else float("nan")
    _kpi_grid([
        ("OLS Sample (Post-FY24)", f"{int(results.ols_model.nobs)}", f"{results.ols_data['Event_Date'].nunique()} events × 31 banks", ""),
        ("In-Sample R²", f"{results.ols_model.rsquared:.4f}", f"Adj. R²: {results.ols_model.rsquared_adj:.4f}", "blue"),
        ("Holdout R² (80/20)", f"{hr2:.3f}" if np.isfinite(hr2) else "—", "Chronological split", "amber"),
        ("M5 Screened Obs", f"{len(results.m5_data):,}", f"{results.m5_data['Event_Date'].nunique()} events", "teal"),
    ])

    t1, t2, t3, t4 = st.tabs(["OLS & HC1 SEs", "Diagnostics (VIF / Holdout)", "CAR[0,+5] & 2-Way Cluster", "Fama–French 3F/4F"])

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Baseline OLS (CAR[−1,+1])**")
            st.dataframe(results.ols_summary_table[["Term", "Coefficient", "Std_Error", "t_stat", "p_value"]].style.format({
                "Coefficient": "{:.6f}", "Std_Error": "{:.6f}", "t_stat": "{:+.2f}", "p_value": "{:.4f}",
            }), width="stretch", hide_index=True)
        with c2:
            st.markdown("**HC1 Robust SEs (CAR[−1,+1])**")
            st.dataframe(results.ols_hc1_table[["Term", "Coefficient", "HC1_Std_Error", "HC1_t_stat", "HC1_p_value"]].style.format({
                "Coefficient": "{:.6f}", "HC1_Std_Error": "{:.6f}", "HC1_t_stat": "{:+.2f}", "HC1_p_value": "{:.4f}",
            }), width="stretch", hide_index=True)
        _insight(
            "<strong>Reading Guide:</strong> None of the three explanatory variables (<code>Repo_Change_bps</code>, "
            "<code>Is_PSB</code>, <code>CASA_Ratio_Pct</code>) is statistically significant at the 5% level on the full 31-bank universe."
        )

    with t2:
        c1, c2 = st.columns([1.3, 1])
        with c1:
            _plot(chart_residuals_vs_fitted(results.ols_model), key="bi_chart_15")
        with c2:
            st.markdown("**Variance Inflation Factors (VIF)**")
            st.dataframe(results.vif_table.style.format({"VIF": "{:.3f}"}), width="stretch", hide_index=True)
            st.markdown("**Chronological 80/20 Holdout**")
            st.dataframe(results.holdout_result, width="stretch", hide_index=True)

    with t3:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Window Comparison (Screened Sample)**")
            st.dataframe(results.window_summary.style.format({"Mean_CAR_pct": "{:+.3f}%", "Median_CAR_pct": "{:+.3f}%", "Std_CAR_pct": "{:.3f}%"}), width="stretch", hide_index=True)
            st.markdown("**Paired Event-Level t-Test**")
            st.dataframe(results.paired_test_result, width="stretch", hide_index=True)
        with c2:
            st.markdown("**Two-Way Clustered SEs (Bank × Event)**")
            st.dataframe(results.two_way_cluster_table, width="stretch", hide_index=True)
            st.markdown("**CAR[0,+5] OLS (HC1 Robust SEs)**")
            st.dataframe(results.robust_05_results, width="stretch", hide_index=True)

    with t4:
        if results.ff_decision_summary.empty:
            st.warning("IIM Ahmedabad Fama–French CSV unavailable.")
        else:
            st.caption(
                f"IIMA Indian Fama–French & Momentum Daily Library: {results.ff_info.get('aligned_sessions', 0):,} aligned sessions "
                f"({results.ff_info.get('aligned_min', '?')} to {results.ff_info.get('aligned_max', '?')})."
            )
            c1, c2 = st.columns([1.4, 1])
            with c1:
                st.dataframe(results.ff_decision_summary.round(4), width="stretch", hide_index=True)
            with c2:
                st.dataframe(results.ff_loadings_mean.round(4), width="stretch")


def render_powerbi_and_data(results: StudyResults, meta: dict[str, Any]) -> None:
    _sec_head("Power BI Integration, Sources & Data Audit", "Connect directly to Power BI Desktop using the pre-built star-schema CSVs, or inspect embedded live reports.")

    # Optional Power BI Service Embed slot (no broken iframe if not configured)
    pbi_url = ""
    try:
        pbi_url = str(st.secrets.get("POWERBI_EMBED_URL", "")).strip()
    except Exception:
        pbi_url = ""
    if not pbi_url:
        pbi_url = os.environ.get("POWERBI_EMBED_URL", "").strip()

    if pbi_url:
        st.markdown("**Live Embedded Power BI Report**")
        components.iframe(pbi_url, height=620, scrolling=True)
    else:
        _insight(
            "<strong>Optional Power BI Embed:</strong> To embed a published Power BI report right here inside Streamlit, "
            "connect the 3 star-schema CSVs below in Power BI Desktop, publish to web/workspace, and set "
            "<code>POWERBI_EMBED_URL</code> in Streamlit Cloud Secrets."
        )

    # One-click Power BI Star-Schema downloads
    c1, c2, c3 = st.columns(3)
    for col, fname, label in [
        (c1, "dim_banks.csv", "Download dim_banks.csv"),
        (c2, "dim_rbi_events.csv", "Download dim_rbi_events.csv"),
        (c3, "fact_bank_event_cars.csv", "Download fact_bank_event_cars.csv"),
    ]:
        fpath = POWERBI_DIR / fname
        if fpath.exists():
            with col:
                st.download_button(label, data=fpath.read_bytes(), file_name=fname, mime="text/csv", width="stretch")

    st.markdown("**31-Bank Universe & Data Availability Status**")
    st.dataframe(results.bank_availability_df, width="stretch", hide_index=True)

    with st.expander("M2 Cleaning Audit Log & Official Primary References"):
        st.dataframe(results.cleaning_log, width="stretch", hide_index=True)
        st.markdown(
            f"- **Market Data:** Yahoo Finance (`auto_adjust=True`) · Retrieved: `{meta.get('retrieved_at_ist', 'N/A')}`\n"
            f"- **RBI Historical MPC Series:** [{RBI_HISTORICAL_SOURCE}]({RBI_HISTORICAL_SOURCE})\n"
            f"- **RBI 7 Oct 2026 (+25 bps):** [Press Release 63742](https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid=63742)\n"
            f"- **RBI 4 Dec 2026 (+50 bps):** [Press Release 64116]({RBI_DEC_2026_RELEASE})"
        )


def render_appendix_m6(results: StudyResults) -> None:
    _sec_head("Appendix: M6 Automated Treasury Research Note", "Academic appendix preserving the M6 rubric (fact pack → Gemini draft → Python number check → human sign-off).")
    fact_pack = build_fact_pack(results)

    api_key = ""
    try:
        api_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        api_key = ""
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    st.session_state.setdefault("m6_state", {
        "ai_json": None, "raw_reply": None, "model_used": None, "error": None,
        "number_check": {"status": "PENDING", "valid_claims": 0, "invalid_claims": [], "schema_check": "PENDING", "prose_digit_check": "PENDING", "prose_number_word_check": "PENDING"},
    })

    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.caption(f"API Key: {'Configured' if api_key else 'Not configured (optional — add GEMINI_API_KEY in Secrets)'}")
        if st.button("Draft Note from Fact Pack", disabled=not bool(api_key), key="m6_gen_btn"):
            with st.spinner("Generating & validating..."):
                st.session_state["m6_state"] = generate_gemini_note(fact_pack, api_key=api_key)
    with c2:
        nc = st.session_state["m6_state"]["number_check"]
        cls = "pill-pass" if nc["status"] == "PASS" else ("pill-fail" if nc["status"] == "FAIL" else "pill-pending")
        st.markdown(f'Validation: <span class="badge-pill {cls}">{nc["status"]}</span>', unsafe_allow_html=True)

    ai_json = st.session_state["m6_state"]["ai_json"]
    if ai_json:
        for b in ai_json.get("bullets", []):
            st.markdown(f"- {b}")
        st.dataframe(pd.DataFrame(ai_json.get("numeric_claims", [])), width="stretch", hide_index=True)

    r1, r2 = st.columns(2)
    with r1:
        reviewer = st.text_input("Reviewer Name", value="", key="m6_rev")
    with r2:
        decision = st.selectbox("Sign-off", ["PENDING", "APPROVED", "REJECTED"], index=0, key="m6_dec")
    so = evaluate_human_signoff(ai_json, nc, reviewer, decision)
    s_cls = "pill-pass" if so["status"] == "APPROVED" else ("pill-fail" if so["status"] == "BLOCKED" else "pill-pending")
    st.markdown(f'Human Sign-off: <span class="badge-pill {s_cls}">{so["status"]}</span> — {so["reason"]}', unsafe_allow_html=True)

    with st.expander("View Computed Fact Pack JSON"):
        st.json(fact_pack)
