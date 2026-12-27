"""Page renderers for all 8 sections (A–H) of the Streamlit Financial Analytics Terminal."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.charts import (
    chart_aar_lines,
    chart_adjusted_prices,
    chart_bank_car_bar,
    chart_car_by_decision,
    chart_casa_bar,
    chart_casa_vs_car_scatter,
    chart_correlation_heatmap,
    chart_daily_returns_boxplot,
    chart_decision_counts,
    chart_normalized_prices,
    chart_policy_timeline,
    chart_repo_rate_history,
    chart_residuals_vs_fitted,
    chart_sector_comparison_bars,
)
from utils.ai_desk import (
    build_fact_pack,
    evaluate_human_signoff,
    generate_gemini_note,
)
from utils.constants import BANKS, CASA_COMMON_CUTOFF, MARKET_LABEL, RBI_DEC_2026_RELEASE, RBI_HISTORICAL_SOURCE
from utils.event_study import StudyResults, compute_aar_summary, compute_decision_ttests


def _kpi_card(label: str, value: str, delta: str = "", accent: str = "") -> str:
    cls = f"kpi-card {accent}".strip()
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{delta_html}'
        f'</div>'
    )


def _section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="section-header"><h3>{title}</h3><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def _build_research_summary_md(results: StudyResults, filtered_car: pd.DataFrame, meta: dict[str, Any]) -> str:
    """Create downloadable Markdown research summary reflecting active filters."""
    latest = results.rbi_raw.sort_values("Date").iloc[-1]
    mean_car = filtered_car["CAR_m11"].mean() * 100.0 if not filtered_car.empty else float("nan")
    lines = [
        "# RBI Monetary Policy Impact on Indian Listed Banks — Research Summary",
        "",
        f"- **Data Cut-off:** {results.data_cutoff}",
        f"- **Market Data Retrieved:** {meta.get('retrieved_at_ist', 'N/A')} ({meta.get('source', 'Yahoo Finance')})",
        f"- **Total Banks in Universe:** {len(BANKS)} (12 PSBs + 19 Private & SFBs)",
        f"- **Active Banks with Price History:** {len(results.active_banks)}",
        f"- **RBI MPC Announcements (History):** {len(results.rbi_raw)} ({results.rbi_raw['Date'].min().date()} to {results.rbi_raw['Date'].max().date()})",
        f"- **Latest Verified RBI Decision:** {latest['Date'].date()} — {latest['Decision']} ({latest['Repo_Change_bps']:+.0f} bps to {latest['Repo_Rate_After']:.2f}%, {latest['Policy_Stance']})",
        f"- **Filtered Bank-Event Observations:** {len(filtered_car)}",
        f"- **Filtered Mean CAR[-1,+1]:** {mean_car:+.4f}%",
        f"- **Baseline OLS R² / Adj. R² (post-{CASA_COMMON_CUTOFF.date()}):** {results.ols_model.rsquared:.4f} / {results.ols_model.rsquared_adj:.4f} (n={int(results.ols_model.nobs)})",
        "",
        "## Interpretation Safeguards",
        "- Statistical associations do **not** imply causation.",
        "- Announced repo-rate changes are **not** pure market policy surprises.",
        "- CASA ratio is a fixed FY24 snapshot (31-Mar-2024), applied only to events on/after 2024-07-01 in cross-sectional OLS.",
    ]
    return "\n".join(lines)


def render_executive_overview(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_rbi: pd.DataFrame,
    filtered_banks: list[str],
    meta: dict[str, Any],
) -> None:
    _section_header(
        "A. Executive Overview",
        "Live-calculated KPIs from the executed NSE event-study dataset (all filters apply dynamically).",
    )
    latest_rbi = results.rbi_raw.sort_values("Date").iloc[-1]
    psb_active = sum(1 for b in filtered_banks if results.bank_metadata.set_index("Bank").at[b, "Sector"] == "PSB") if filtered_banks else 0
    priv_active = len(filtered_banks) - psb_active
    mean_car_m11 = filtered_car["CAR_m11"].mean() * 100.0 if not filtered_car.empty and filtered_car["CAR_m11"].notna().any() else float("nan")
    market_obs = int(results.prices_clean[filtered_banks].notna().sum().sum()) if filtered_banks else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_kpi_card("Banks in Universe", f"{len(BANKS)}", f"{len(results.active_banks)} active · {len(filtered_banks)} filtered"), unsafe_allow_html=True)
    with c2:
        st.markdown(_kpi_card("PSB / Private Split", f"{psb_active} / {priv_active}", "Universe: 12 PSBs · 19 Private/SFBs", "teal"), unsafe_allow_html=True)
    with c3:
        st.markdown(_kpi_card("RBI Announcements", f"{len(filtered_rbi)}", f"{int(filtered_car['Event_Date'].nunique())} events with CAR data", "amber"), unsafe_allow_html=True)
    with c4:
        st.markdown(_kpi_card("Daily Observations", f"{market_obs:,}", f"{len(results.trading_calendar):,} Nifty trading sessions"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        car_str = f"{mean_car_m11:+.3f}%" if np.isfinite(mean_car_m11) else "N/A"
        accent = "teal" if np.isfinite(mean_car_m11) and mean_car_m11 >= 0 else "coral"
        st.markdown(_kpi_card("Avg CAR[−1,+1]", car_str, f"{len(filtered_car):,} bank-event obs", accent), unsafe_allow_html=True)
    with c6:
        st.markdown(_kpi_card("Latest RBI Repo", f"{latest_rbi['Repo_Rate_After']:.2f}%", f"{latest_rbi['Date'].strftime('%d %b %Y')} · {latest_rbi['Repo_Change_bps']:+.0f} bps ({latest_rbi['Decision']})", "coral"), unsafe_allow_html=True)
    with c7:
        st.markdown(_kpi_card("OLS R² (Post-FY24)", f"{results.ols_model.rsquared:.4f}", f"Adj. R²: {results.ols_model.rsquared_adj:.4f} · n={int(results.ols_model.nobs)}"), unsafe_allow_html=True)
    with c8:
        st.markdown(_kpi_card("Data Cut-off", f"{results.data_cutoff}", f"Mode: {meta.get('load_mode', 'cache').upper()} · {meta.get('retrieved_at_ist', '')[:16]}", "teal"), unsafe_allow_html=True)

    st.markdown(
        '<div class="callout-note"><strong>Research Safeguard:</strong> This platform reports <em>statistical associations</em> '
        'around announced RBI MPC repo-rate decisions using a 120-session Market Model [−130, −11] benchmarked to Nifty 50. '
        'Repo-rate changes are <strong>not</strong> pure market policy surprises, and findings do not constitute causal proof or investment advice.</div>',
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.45, 1])
    with col_left:
        st.plotly_chart(chart_repo_rate_history(filtered_rbi), width="stretch")
    with col_right:
        st.plotly_chart(chart_decision_counts(filtered_rbi), width="stretch")

    # Quick decision-type CAR summary
    _, filt_ttest = compute_decision_ttests(filtered_car) if not filtered_car.empty else (pd.DataFrame(), pd.DataFrame())
    col_a, col_b = st.columns([1.3, 1])
    with col_a:
        filt_event_car = (
            filtered_car.dropna(subset=["CAR_m11"])
            .groupby(["Event_Date", "Decision"], as_index=False)
            .agg(Event_Mean_CAR=("CAR_m11", "mean"), Banks_In_Event=("Bank", "nunique"))
        )
        if not filt_event_car.empty:
            st.plotly_chart(chart_policy_timeline(filt_event_car), width="stretch")
    with col_b:
        st.markdown("**Event-Level Mean CAR[−1,+1] One-Sample t-Test (H₀: Mean = 0)**")
        if not filt_ttest.empty:
            disp = filt_ttest.copy()
            st.dataframe(
                disp.style.format({
                    "Mean_CAR_pct": "{:+.3f}%",
                    "Median_CAR_pct": "{:+.3f}%",
                    "Std_CAR_pct": "{:.3f}%",
                    "t_stat_vs_zero": "{:+.3f}",
                    "p_value_two_sided": "{:.4f}",
                }, na_rep="—"),
                width="stretch",
                hide_index=True,
            )
        st.download_button(
            "Download Filtered CAR Data (CSV)",
            data=filtered_car.to_csv(index=False).encode("utf-8"),
            file_name="filtered_bank_event_car.csv",
            mime="text/csv",
            width="stretch",
        )
        st.download_button(
            "Download Research Summary (Markdown)",
            data=_build_research_summary_md(results, filtered_car, meta).encode("utf-8"),
            file_name="rbi_bank_research_summary.md",
            mime="text/markdown",
            width="stretch",
        )


def render_rbi_policy_analysis(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_rbi: pd.DataFrame,
    filtered_banks: list[str],
) -> None:
    _section_header(
        "B. RBI Monetary Policy Analysis",
        "Repo-rate cycles, MPC decision history, AAR[−10,+10] paths, and CAR distributions across Hikes, Cuts & Holds.",
    )
    col1, col2 = st.columns([1.6, 1])
    with col1:
        st.plotly_chart(chart_repo_rate_history(filtered_rbi), width="stretch")
    with col2:
        st.plotly_chart(chart_decision_counts(filtered_rbi), width="stretch")

    # Dynamic AAR filtered to selected banks & events
    if not filtered_car.empty and not results.abnormal_returns_df.empty:
        valid_pairs = filtered_car[["Event_Date", "Bank"]].drop_duplicates()
        filt_ar = results.abnormal_returns_df.merge(valid_pairs, on=["Event_Date", "Bank"], how="inner")
        aar_filt = compute_aar_summary(filt_ar, filtered_car)
    else:
        aar_filt = pd.DataFrame(columns=["Decision", "Relative_Day", "AAR", "N_Events"])

    c_aar, c_box = st.columns([1.35, 1])
    with c_aar:
        st.plotly_chart(chart_aar_lines(aar_filt), width="stretch")
    with c_box:
        event_car_m = (
            filtered_car.dropna(subset=["CAR_m11"])
            .groupby(["Event_Date", "Decision"], as_index=False)
            .agg(CAR_m11=("CAR_m11", "mean"), CAR_05=("CAR_05", "mean"))
        )
        window_choice = st.radio("CAR Window", ["CAR[−1,+1]", "CAR[0,+5]"], horizontal=True, key="rbi_car_win")
        w_col = "CAR_m11" if window_choice == "CAR[−1,+1]" else "CAR_05"
        st.plotly_chart(chart_car_by_decision(event_car_m, col=w_col, title=f"Event-Level {window_choice} by Decision"), width="stretch")

    st.markdown("**Notable Historical & Recent RBI MPC Announcement Dates**")
    notable = results.specific_events_table.copy()
    if not filtered_rbi.empty:
        notable = notable[notable["Event_Date"].isin(filtered_rbi["Date"])]
    if not notable.empty:
        st.dataframe(
            notable.style.format({
                "Event_Date": lambda d: d.strftime("%Y-%m-%d"),
                "Repo_Change_bps": "{:+.0f}",
                "Repo_Rate_After": "{:.2f}%",
                "Mean_CAR_m11_pct": "{:+.3f}%",
                "Mean_CAR_05_pct": "{:+.3f}%",
            }),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Full Filtered RBI MPC Announcement Register"):
        reg = filtered_rbi[["Date", "Decision", "Repo_Change_bps", "Repo_Rate_After", "SDF_Rate", "MSF_Rate", "Policy_Stance"]].copy()
        st.dataframe(
            reg.style.format({
                "Date": lambda d: d.strftime("%Y-%m-%d"),
                "Repo_Change_bps": "{:+.0f}",
                "Repo_Rate_After": "{:.2f}%",
                "SDF_Rate": "{:.2f}%",
                "MSF_Rate": "{:.2f}%",
            }, na_rep="—"),
            width="stretch",
            hide_index=True,
        )


def render_bank_comparison(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_prices: pd.DataFrame,
    filtered_returns: pd.DataFrame,
    filtered_banks: list[str],
) -> None:
    _section_header(
        "C. Bank Performance Comparison",
        "Search and compare any subset of the 31 NSE-listed scheduled commercial banks alongside Nifty 50.",
    )
    default_core = [b for b in ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Mahindra Bank"] if b in filtered_banks]
    if not default_core:
        default_core = filtered_banks[:5]

    col_sel, col_win = st.columns([2.2, 1])
    with col_sel:
        compare_banks = st.multiselect(
            "Select banks to compare (searchable across active universe):",
            options=filtered_banks,
            default=default_core,
            key="compare_banks_select",
        )
    with col_win:
        include_nifty = st.checkbox("Overlay Nifty 50 benchmark", value=True, key="compare_nifty")
        car_metric = st.radio("CAR Metric", ["CAR[−1,+1]", "CAR[0,+5]"], horizontal=True, key="bank_car_metric")
        car_col = "CAR_m11" if car_metric == "CAR[−1,+1]" else "CAR_05"

    if not compare_banks:
        st.info("Select at least one bank above to inspect price, return, and event-reaction charts.")
        return

    norm_cols = compare_banks + ([MARKET_LABEL] if include_nifty and MARKET_LABEL in filtered_prices.columns else [])
    st.plotly_chart(chart_normalized_prices(filtered_prices, norm_cols), width="stretch")

    c1, c2 = st.columns([1.15, 1])
    with c1:
        focus_bank = st.selectbox("Inspect individual bank price history:", options=compare_banks, key="focus_single_bank")
        st.plotly_chart(chart_adjusted_prices(filtered_prices, focus_bank), width="stretch")
    with c2:
        st.plotly_chart(chart_daily_returns_boxplot(filtered_returns, norm_cols), width="stretch")

    sub_car = filtered_car[filtered_car["Bank"].isin(compare_banks)]
    c3, c4 = st.columns([1.1, 1.3])
    with c3:
        st.plotly_chart(
            chart_bank_car_bar(sub_car, col=car_col, title=f"Selected Banks — Mean {car_metric}"),
            width="stretch",
        )
    with c4:
        st.markdown(f"**Bank-Wise Event Reaction Pivot ({car_metric}, %)**")
        piv = sub_car.pivot_table(index="Bank", columns="Decision", values=car_col, aggfunc="mean") * 100.0
        counts = sub_car.groupby("Bank")["Event_Date"].nunique().rename("Events")
        summary_tbl = piv.join(counts).round(3)
        st.dataframe(summary_tbl, width="stretch")

    with st.expander("View All Filtered Banks — Mean CAR Ranking"):
        st.plotly_chart(
            chart_bank_car_bar(filtered_car, col=car_col, title=f"Full Filtered Universe — Mean {car_metric}"),
            width="stretch",
        )

    with st.expander("Daily Return Correlation Matrix (Selected Banks + Nifty 50)"):
        corr_sub = filtered_returns[norm_cols].corr(min_periods=60)
        st.plotly_chart(chart_correlation_heatmap(corr_sub), width="stretch")


def render_public_vs_private(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_banks: list[str],
) -> None:
    _section_header(
        "D. Public vs Private Sector Banks",
        "Comparing abnormal returns, CAR windows, CASA ratios, and dispersion across 12 PSBs and 19 Private/SFBs.",
    )
    meta_sub = results.bank_metadata[results.bank_metadata["Bank"].isin(filtered_banks)].copy()
    psb_car = filtered_car[filtered_car["Sector"] == "PSB"]
    priv_car = filtered_car[filtered_car["Sector"] == "Private"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        v = f"{psb_car['CAR_m11'].mean()*100:+.3f}%" if not psb_car.empty else "N/A"
        st.markdown(_kpi_card("PSB Mean CAR[−1,+1]", v, f"{len(psb_car):,} obs"), unsafe_allow_html=True)
    with c2:
        v = f"{priv_car['CAR_m11'].mean()*100:+.3f}%" if not priv_car.empty else "N/A"
        st.markdown(_kpi_card("Private Mean CAR[−1,+1]", v, f"{len(priv_car):,} obs", "teal"), unsafe_allow_html=True)
    with c3:
        psb_casa = meta_sub.loc[meta_sub["Sector"] == "PSB", "CASA_Ratio_Pct"].mean()
        st.markdown(_kpi_card("PSB Mean FY24 CASA", f"{psb_casa:.2f}%" if np.isfinite(psb_casa) else "N/A", "Fixed Mar-2024 snapshot"), unsafe_allow_html=True)
    with c4:
        priv_casa = meta_sub.loc[meta_sub["Sector"] == "Private", "CASA_Ratio_Pct"].mean()
        st.markdown(_kpi_card("Private Mean FY24 CASA", f"{priv_casa:.2f}%" if np.isfinite(priv_casa) else "N/A", "Fixed Mar-2024 snapshot", "teal"), unsafe_allow_html=True)

    st.markdown(
        '<div class="callout-note"><strong>Sample Note:</strong> Comparisons reflect currently filtered banks, dates, and RBI decision types. '
        'Note that <strong>IDBI Bank</strong> is classified as Private per RBI reclassification w.e.f. 21 January 2019 (LIC majority stake), '
        'and <strong>Jammu &amp; Kashmir Bank</strong> is a Private Sector SCB under RBI classification despite J&amp;K UT Govt shareholding.</div>',
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(chart_sector_comparison_bars(filtered_car), width="stretch")
    with col_b:
        summary_rows = []
        for sec in ["PSB", "Private"]:
            s_car = filtered_car[filtered_car["Sector"] == sec]
            s_meta = meta_sub[meta_sub["Sector"] == sec]
            if s_car.empty:
                continue
            summary_rows.append({
                "Sector": sec,
                "Banks": int(s_meta["Bank"].nunique()),
                "Obs (CAR[−1,+1])": int(s_car["CAR_m11"].notna().sum()),
                "Mean CAR[−1,+1]": f"{s_car['CAR_m11'].mean()*100:+.3f}%",
                "Median CAR[−1,+1]": f"{s_car['CAR_m11'].median()*100:+.3f}%",
                "Mean CAR[0,+5]": f"{s_car['CAR_05'].mean()*100:+.3f}%",
                "Mean Beta (MM)": f"{s_car['Beta_Market_Model'].mean():.3f}",
                "Mean FY24 CASA": f"{s_meta['CASA_Ratio_Pct'].mean():.2f}%",
            })
        st.markdown("**Sector Summary Table**")
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    st.plotly_chart(
        chart_bank_car_bar(filtered_car, col="CAR_m11", title="Cross-Bank Distribution: Mean CAR[−1,+1] (Navy = PSB, Teal = Private/SFB)"),
        width="stretch",
    )


def render_casa_analysis(
    results: StudyResults,
    filtered_car: pd.DataFrame,
    filtered_banks: list[str],
) -> None:
    _section_header(
        "E. CASA Ratio Analysis (Fixed FY24 Snapshot)",
        "Current Account & Savings Account ratios as of 31 March 2024 — fixed cross-sectional characteristic, not a time series.",
    )
    st.markdown(
        '<div class="callout-warn"><strong>Temporal-Consistency Safeguard:</strong> CASA ratios below are a '
        '<strong>fixed FY24/Q4FY24 snapshot (as of 31 March 2024)</strong>. To prevent look-ahead bias, the cross-sectional OLS '
        'in M4/M5 pairs CASA strictly with RBI announcements on or after <strong>1 July 2024</strong>.</div>',
        unsafe_allow_html=True,
    )
    meta_sub = results.bank_metadata[results.bank_metadata["Bank"].isin(filtered_banks)].copy()

    c1, c2 = st.columns([1.05, 1.15])
    with c1:
        st.plotly_chart(chart_casa_bar(meta_sub), width="stretch")
    with c2:
        scatter_scope = st.radio(
            "CAR sample for CASA scatter:",
            ["Post-FY24 Cutoff (≥ 2024-07-01, Look-Ahead Free)", "All Filtered Events (Exploratory)"],
            key="casa_scatter_scope",
        )
        sc_df = filtered_car[filtered_car["Event_Date"] >= CASA_COMMON_CUTOFF] if "Post-FY24" in scatter_scope else filtered_car
        if not sc_df.empty:
            st.plotly_chart(chart_casa_vs_car_scatter(sc_df, col="CAR_m11"), width="stretch")
        else:
            st.info("No post-2024-07-01 events match the current filters.")

    st.markdown("**FY24 CASA Disclosure Source & Audit Table**")
    cols_show = ["Bank", "Sector", "Sub_Category", "CASA_Ratio_Pct", "CASA_AsOf", "Source_Type", "Audit_Status", "CASA_Source", "CASA_Source_URL"]
    st.dataframe(
        meta_sub[cols_show].sort_values(["Sector", "CASA_Ratio_Pct"], ascending=[True, False]),
        column_config={
            "CASA_Ratio_Pct": st.column_config.NumberColumn("CASA (%)", format="%.2f%%"),
            "CASA_Source_URL": st.column_config.LinkColumn("Source Link", display_text="Open Disclosure"),
        },
        width="stretch",
        hide_index=True,
    )


def render_statistical_research(results: StudyResults) -> None:
    _section_header(
        "F. Statistical Research & Econometric Diagnostics (M4–M5)",
        "Market Model, Cross-Sectional OLS, HC1 Robust SEs, VIF, Residual Diagnostics, Holdout R², Two-Way Clustering & Fama–French 3F/4F.",
    )
    st.markdown(
        '<div class="info-panel"><strong>Model Specifications:</strong><br>'
        '• <b>Market Model (120 sessions, [−130, −11]):</b> <code>R_it = α_ie + β_ie · R_mt + ε_it</code><br>'
        '• <b>Cross-Sectional OLS (events ≥ 2024-07-01):</b> <code>CAR_ie = γ0 + γ1 · RepoChange_bps + γ2 · PSB_i + γ3 · CASA_i + u_ie</code>'
        '</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(_kpi_card("OLS Observations", f"{int(results.ols_model.nobs)}", f"{results.ols_data['Event_Date'].nunique()} post-FY24 events"), unsafe_allow_html=True)
    with k2:
        st.markdown(_kpi_card("In-Sample R²", f"{results.ols_model.rsquared:.4f}", f"Adj. R²: {results.ols_model.rsquared_adj:.4f}", "teal"), unsafe_allow_html=True)
    with k3:
        hr2 = results.holdout_result["Holdout_R2"].iloc[0] if "Holdout_R2" in results.holdout_result.columns else float("nan")
        st.markdown(_kpi_card("Holdout R² (80/20)", f"{hr2:.4f}" if np.isfinite(hr2) else "N/A", "Chronological event split", "amber"), unsafe_allow_html=True)
    with k4:
        st.markdown(_kpi_card("M5 Screened Obs", f"{len(results.m5_data):,}", f"{results.m5_data['Event_Date'].nunique()} events ([−1,+5] screen)"), unsafe_allow_html=True)

    tab_ols, tab_diag, tab_m5, tab_ff = st.tabs([
        "M4 Baseline & HC1 OLS",
        "M5 Diagnostics (VIF / Residuals / Holdout)",
        "M5 Robustness Windows & 2-Way Cluster",
        "Fama–French 3F / Carhart 4F",
    ])

    with tab_ols:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Conventional OLS — CAR[−1,+1]**")
            st.dataframe(results.ols_summary_table[["Term", "Coefficient", "Std_Error", "t_stat", "p_value"]].style.format({
                "Coefficient": "{:.6f}", "Std_Error": "{:.6f}", "t_stat": "{:+.3f}", "p_value": "{:.4f}",
            }), width="stretch", hide_index=True)
        with col2:
            st.markdown("**HC1 Heteroskedasticity-Robust SEs — CAR[−1,+1]**")
            st.dataframe(results.ols_hc1_table[["Term", "Coefficient", "HC1_Std_Error", "HC1_t_stat", "HC1_p_value"]].style.format({
                "Coefficient": "{:.6f}", "HC1_Std_Error": "{:.6f}", "HC1_t_stat": "{:+.3f}", "HC1_p_value": "{:.4f}",
            }), width="stretch", hide_index=True)

        st.markdown(
            "**Plain-English Guide:** `Repo_Change_bps` measures the basis-point change in the announced repo rate "
            "(positive = hike, negative = cut). A p-value < 0.05 suggests the association is unlikely to be zero by chance "
            "under that covariance estimator, **not** that the policy caused the return."
        )
        with st.expander("Full Statsmodels HC1 Summary Output"):
            st.code(str(results.ols_hc1.summary()), language="text")

    with tab_diag:
        c_res, c_vif = st.columns([1.35, 1])
        with c_res:
            st.plotly_chart(chart_residuals_vs_fitted(results.ols_model), width="stretch")
        with c_vif:
            st.markdown("**Variance Inflation Factors (VIF)**")
            st.dataframe(results.vif_table.style.format({"VIF": "{:.3f}"}), width="stretch", hide_index=True)
            st.caption("VIF near 1.0 indicates negligible multicollinearity among Repo Change, PSB dummy, and FY24 CASA.")
            st.markdown("**Chronological Holdout Validation (80/20 by Event Date)**")
            st.dataframe(results.holdout_result, width="stretch", hide_index=True)
            st.caption("A negative Holdout R² means the linear cross-sectional model performs worse out-of-sample than predicting the test mean — common in short-horizon event studies.")

    with tab_m5:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Primary CAR[−1,+1] vs Robustness CAR[0,+5]**")
            st.dataframe(results.window_summary.style.format({
                "Mean_CAR_pct": "{:+.4f}%", "Median_CAR_pct": "{:+.4f}%", "Std_CAR_pct": "{:.4f}%",
            }), width="stretch", hide_index=True)
            st.markdown("**Event-Level Paired t-Test (CAR[0,+5] − CAR[−1,+1])**")
            st.dataframe(results.paired_test_result, width="stretch", hide_index=True)
        with c2:
            st.markdown("**Two-Way Clustered Sensitivity (Bank × Event Date)**")
            st.dataframe(results.two_way_cluster_table, width="stretch", hide_index=True)
            st.caption("Addresses repeated observations across banks and within same-day RBI events. Asymptotic normal p-values should be treated as a sensitivity check given modest cluster counts.")

        st.markdown("**M5 Robustness Regression: CAR[0,+5] with HC1 Robust SEs**")
        st.dataframe(results.robust_05_results, width="stretch", hide_index=True)

        with st.expander("Union Budget & RBI Window Overlap Screening Log"):
            st.dataframe(results.event_index_table, width="stretch", hide_index=True)

    with tab_ff:
        if results.ff_decision_summary.empty:
            st.warning(
                f"IIM Ahmedabad Fama–French daily factor dataset could not be retrieved automatically "
                f"(status: {results.ff_info.get('status', 'unavailable')}). "
                f"Market Model results remain fully intact. To enable FF3/FF4, place the IIMA daily CSV in `data/IIMA_FF_Daily_Factors.csv`."
            )
        else:
            st.success(
                f"Loaded IIMA Indian Fama–French & Momentum Daily Factors "
                f"({results.ff_info.get('aligned_sessions', 0):,} aligned trading sessions: "
                f"{results.ff_info.get('aligned_min', '?')} to {results.ff_info.get('aligned_max', '?')})."
            )
            c_ff1, c_ff2 = st.columns([1.4, 1])
            with c_ff1:
                st.markdown("**Event-Level Mean CAR[−1,+1]: FF 3-Factor vs Carhart 4-Factor**")
                st.dataframe(results.ff_decision_summary.round(4), width="stretch", hide_index=True)
            with c_ff2:
                st.markdown("**Mean Factor Loadings (4-Factor Model)**")
                st.dataframe(results.ff_loadings_mean.round(4), width="stretch")
            if results.ff4_ols_hc1 is not None:
                with st.expander("Cross-Sectional OLS on Carhart 4-Factor CAR[−1,+1] (HC1)"):
                    st.code(str(results.ff4_ols_hc1.summary()), language="text")


def render_ai_treasury_desk(results: StudyResults) -> None:
    _section_header(
        "G. AI Treasury Desk (M6)",
        "Deterministic Python fact pack → Gemini draft → Automated numeric/prose verification → Explicit human sign-off gate.",
    )
    fact_pack = build_fact_pack(results)

    # Check if secret is configured cleanly (never print or expose key value)
    api_key = ""
    try:
        api_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        api_key = ""
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if "m6_state" not in st.session_state:
        st.session_state["m6_state"] = {
            "ai_json": None,
            "raw_reply": None,
            "model_used": None,
            "error": None,
            "number_check": {"status": "PENDING", "valid_claims": 0, "invalid_claims": [], "schema_check": "PENDING", "prose_digit_check": "PENDING", "prose_number_word_check": "PENDING"},
        }

    col_ctrl, col_status = st.columns([1.5, 1])
    with col_ctrl:
        st.markdown(
            f"**Gemini API Key Status:** {'Configured via secret/env' if api_key else 'Not configured (set `GEMINI_API_KEY` in env or `.streamlit/secrets.toml`)'}"
        )
        if st.button("Generate Gemini Treasury Research Note", disabled=not bool(api_key), key="btn_run_gemini"):
            with st.spinner("Calling Google Gemini and running deterministic validation..."):
                st.session_state["m6_state"] = generate_gemini_note(fact_pack, api_key=api_key)
    with col_status:
        nc = st.session_state["m6_state"]["number_check"]
        st_cls = "status-pass" if nc["status"] == "PASS" else ("status-fail" if nc["status"] == "FAIL" else "status-pending")
        st.markdown(f'Validation Status: <span class="status-pill {st_cls}">{nc["status"]}</span>', unsafe_allow_html=True)

    if st.session_state["m6_state"].get("error"):
        st.error(st.session_state["m6_state"]["error"])

    ai_json = st.session_state["m6_state"]["ai_json"]
    if ai_json:
        c_note, c_check = st.columns([1.3, 1])
        with c_note:
            st.markdown(f"**AI-Generated Treasury Note** (`{st.session_state['m6_state']['model_used']}`)")
            for b in ai_json.get("bullets", []):
                st.markdown(f"- {b}")
            st.markdown("**Limitations**")
            for lim in ai_json.get("limitations", []):
                st.markdown(f"- {lim}")
            st.caption(ai_json.get("human_review", ""))
        with c_check:
            st.markdown("**Verified Numeric Claims**")
            st.dataframe(pd.DataFrame(ai_json.get("numeric_claims", [])), width="stretch", hide_index=True)
            st.json(nc)
    else:
        st.info(
            "No live Gemini response generated in this dashboard session. "
            "Never mark M6 as **APPROVED** without a live generated draft, automated `PASS` check, and explicit reviewer sign-off."
        )

    st.markdown("---")
    st.markdown("**Human Review & Sign-Off Gate**")
    c_r1, c_r2, c_r3 = st.columns([1.2, 1, 1.5])
    with c_r1:
        reviewer = st.text_input("Reviewer Name(s)", value="", placeholder="Enter reviewer name after inspecting draft", key="m6_reviewer")
    with c_r2:
        decision = st.selectbox("Decision", ["PENDING", "APPROVED", "REJECTED"], index=0, key="m6_decision")
    with c_r3:
        notes = st.text_input("Review Notes", value="", placeholder="Optional audit comment", key="m6_notes")

    signoff = evaluate_human_signoff(ai_json, nc, reviewer, decision, notes)
    so_cls = "status-pass" if signoff["status"] == "APPROVED" else ("status-fail" if signoff["status"] == "BLOCKED" else "status-pending")
    st.markdown(
        f'Human Review Status: <span class="status-pill {so_cls}">{signoff["status"]}</span> — {signoff["reason"]}',
        unsafe_allow_html=True,
    )

    with st.expander("Inspect Python-Computed Fact Pack (JSON sent to Gemini)"):
        st.json(fact_pack)


def render_data_and_sources(results: StudyResults, meta: dict[str, Any]) -> None:
    _section_header(
        "H. Data Inventory, Sources & Methodology",
        "Complete 31-bank NSE universe, Yahoo Finance retrieval metadata, RBI references, CASA disclosures, and audit log.",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(_kpi_card("Market Data Source", "Yahoo Finance", meta.get("source", "yfinance")), unsafe_allow_html=True)
    with c2:
        st.markdown(_kpi_card("Last Retrieved (IST)", str(meta.get("retrieved_at_ist", "N/A"))[:19], f"Mode: {meta.get('load_mode', 'cache')}", "teal"), unsafe_allow_html=True)
    with c3:
        st.markdown(_kpi_card("Non-Nifty Dates Cleaned", f"{results.non_nifty_dates_count}", "Prevents 119-pair NaN bug", "amber"), unsafe_allow_html=True)

    st.markdown("**1. Bank Universe & Historical Data Availability (All 31 NSE-Listed SCBs)**")
    avail = results.bank_availability_df.copy()
    st.dataframe(avail, width="stretch", hide_index=True)

    st.markdown("**2. M2 Data Cleaning Audit Log**")
    st.dataframe(results.cleaning_log, width="stretch", hide_index=True)

    st.markdown("**3. Primary Sources & Official References**")
    st.markdown(
        f"""
        - **RBI Historical MPC Series:** [measure.thisindianlife.today/data/rates-mpc]({RBI_HISTORICAL_SOURCE})
        - **RBI Official Monetary Policy Archive:** [rbi.org.in/Scripts/Annualpolicy.aspx](https://www.rbi.org.in/Scripts/Annualpolicy.aspx)
        - **RBI 7 Oct 2026 MPC Resolution (+25 bps to 5.50%):** [Press Release 63742](https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid=63742)
        - **RBI 4 Dec 2026 MPC Resolution (+50 bps to 6.00%):** [Press Release 64116]({RBI_DEC_2026_RELEASE})
        - **Market Prices:** Yahoo Finance via `yfinance` (`auto_adjust=True`), benchmark `^NSEI` (Nifty 50), start `2016-03-01`
        - **Fama–French & Momentum Factors:** IIM Ahmedabad Data Library (Agarwalla, Jacob & Varma) — status: `{results.ff_info.get('status', 'unavailable')}`
        - **CASA Disclosures:** Fixed FY24/Q4FY24 snapshot (31-Mar-2024); primary vs secondary tiers audited in Tab E.
        """
    )

    st.markdown("**4. Key Methodological Limitations**")
    st.markdown(
        """
        1. **Policy Surprise vs Announced Change:** Actual repo-rate changes are analysed, not surprises relative to OIS/consensus expectations.
        2. **Fixed FY24 CASA Snapshot:** Applied strictly to events ≥ 1 July 2024 in OLS to prevent look-ahead bias; not a time-varying quarterly panel.
        3. **Structural Breaks & Mergers:** 2017/2019/2020 PSB mergers, IDBI Bank reclassification (21 Jan 2019), Yes Bank reconstruction (Mar 2020), and HDFC Ltd merger (1 Jul 2023) create historical comparability caveats.
        4. **Concurrent News & Small-Sample Power:** Macro shocks, bank earnings, and Union Budget proximity can confound short windows.
        5. **Association ≠ Causation:** No finding in this dashboard proves causality or serves as investment advice.
        """
    )
