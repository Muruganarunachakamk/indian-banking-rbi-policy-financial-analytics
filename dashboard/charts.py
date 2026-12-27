"""Reusable interactive Plotly charts for all dashboard views (A–G)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.styles import (
    AMBER,
    CORAL,
    DECISION_COLORS,
    NAVY,
    SECTOR_COLORS,
    SLATE,
    TEAL,
    apply_terminal_theme,
)


def chart_repo_rate_history(rbi_df: pd.DataFrame) -> go.Figure:
    """Step chart of RBI policy repo rate with Hike/Cut/Hold decision markers."""
    df = rbi_df.sort_values("Date").copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Repo_Rate_After"],
            mode="lines",
            line=dict(color=NAVY, width=2.4, shape="hv"),
            name="Repo Rate (%)",
            hovertemplate="<b>%{x|%d %b %Y}</b><br>Repo Rate: %{y:.2f}%<extra></extra>",
        )
    )
    if "SDF_Rate" in df.columns and df["SDF_Rate"].notna().any():
        sdf_df = df.dropna(subset=["SDF_Rate"])
        fig.add_trace(
            go.Scatter(
                x=sdf_df["Date"],
                y=sdf_df["SDF_Rate"],
                mode="lines",
                line=dict(color="#94A3B8", width=1.2, dash="dot", shape="hv"),
                name="SDF Floor (%)",
                hovertemplate="%{x|%d %b %Y} | SDF: %{y:.2f}%<extra></extra>",
            )
        )
    for decision in ["Hike", "Cut", "Hold"]:
        sub = df[df["Decision"] == decision]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["Date"],
                y=sub["Repo_Rate_After"],
                mode="markers",
                name=decision,
                marker=dict(
                    color=DECISION_COLORS[decision],
                    size=9 if decision != "Hold" else 5.5,
                    symbol="triangle-up" if decision == "Hike" else ("triangle-down" if decision == "Cut" else "circle"),
                    line=dict(color="#FFFFFF", width=0.8),
                ),
                customdata=np.stack([sub["Repo_Change_bps"], sub["Policy_Stance"]], axis=-1),
                hovertemplate=(
                    "<b>%{x|%d %b %Y}</b> · " + decision
                    + "<br>Rate: %{y:.2f}% (%{customdata[0]:+.0f} bps)"
                    + "<br>Stance: %{customdata[1]}<extra></extra>"
                ),
            )
        )
    return apply_terminal_theme(fig, "RBI Policy Repo Rate Trajectory & MPC Decisions", "Announcement Date", "Policy Rate (%)", height=400)


def chart_decision_counts(rbi_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing counts of Hike, Cut, and Hold announcements."""
    counts = (
        rbi_df["Decision"].value_counts().reindex(["Hike", "Cut", "Hold"], fill_value=0).reset_index()
    )
    counts.columns = ["Decision", "Count"]
    fig = go.Figure(
        go.Bar(
            x=counts["Decision"],
            y=counts["Count"],
            marker_color=[DECISION_COLORS[d] for d in counts["Decision"]],
            text=counts["Count"],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Announcements: %{y}<extra></extra>",
        )
    )
    apply_terminal_theme(fig, "MPC Decision Breakdown", "Decision Type", "Number of Announcements", height=360, show_legend=False)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(range=[0, max(counts["Count"].max() * 1.22, 5)])
    return fig


def chart_aar_lines(aar_df: pd.DataFrame) -> go.Figure:
    """Average Abnormal Return (AAR) trajectory from trading day -10 to +10 by policy decision."""
    fig = go.Figure()
    if aar_df.empty:
        return apply_terminal_theme(fig, "No AAR data available for current filter", "Relative Day", "AAR (%)")
    for decision in ["Hike", "Cut", "Hold"]:
        sub = aar_df[aar_df["Decision"] == decision].sort_values("Relative_Day")
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["Relative_Day"],
                y=sub["AAR"] * 100.0,
                mode="lines+markers",
                name=f"{decision} (n={int(sub['N_Events'].max())} events)",
                line=dict(color=DECISION_COLORS[decision], width=2.3),
                marker=dict(size=6),
                hovertemplate=(
                    "<b>" + decision + "</b> | Day %{x:+d}<br>AAR: %{y:.3f}%<extra></extra>"
                ),
            )
        )
    fig.add_vline(x=0, line_width=1.4, line_dash="dash", line_color=NAVY, annotation_text="MPC Day 0", annotation_position="top right")
    fig.add_hline(y=0, line_width=1, line_color="#94A3B8")
    apply_terminal_theme(fig, "Average Abnormal Returns (AAR): Day −10 to +10", "Trading Day Relative to Announcement", "AAR (%)", height=410)
    fig.update_xaxes(dtick=2, range=[-10.4, 10.4])
    return fig


def chart_car_by_decision(event_car_df: pd.DataFrame, col: str = "CAR_m11", title: str = "Event-Level CAR[-1,+1] by Decision") -> go.Figure:
    """Box + strip distribution of event-level CAR across Hike, Cut, and Hold."""
    df = event_car_df.dropna(subset=[col]).copy()
    df["CAR_pct"] = df[col] * 100.0
    fig = go.Figure()
    for decision in ["Hike", "Cut", "Hold"]:
        sub = df[df["Decision"] == decision]
        if sub.empty:
            continue
        fig.add_trace(
            go.Box(
                y=sub["CAR_pct"],
                name=decision,
                marker_color=DECISION_COLORS[decision],
                boxmean="sd",
                boxpoints="all",
                jitter=0.35,
                pointpos=-1.6,
                hovertemplate="<b>" + decision + "</b><br>CAR: %{y:.2f}%<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="#64748B")
    apply_terminal_theme(fig, title, "Policy Decision", "CAR (%)", height=380, show_legend=False)
    fig.update_layout(hovermode="closest")
    return fig


def chart_policy_timeline(event_table: pd.DataFrame) -> go.Figure:
    """Bar timeline of event-level mean CAR[-1,+1] across all MPC announcements."""
    df = event_table.sort_values("Event_Date").copy()
    df["CAR_pct"] = df["Event_Mean_CAR"] * 100.0
    colors = [DECISION_COLORS.get(d, SLATE) for d in df["Decision"]]
    fig = go.Figure(
        go.Bar(
            x=df["Event_Date"],
            y=df["CAR_pct"],
            marker_color=colors,
            customdata=np.stack([df["Decision"], df["Banks_In_Event"]], axis=-1),
            hovertemplate="<b>%{x|%d %b %Y}</b> · %{customdata[0]}<br>Mean CAR[−1,+1]: %{y:+.2f}%<br>Banks: %{customdata[1]}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_width=1, line_color="#64748B")
    apply_terminal_theme(fig, "Event-Level Mean CAR[−1,+1] Across RBI MPC Announcements", "MPC Date", "Mean CAR[−1,+1] (%)", height=390, show_legend=False)
    return fig


def chart_normalized_prices(prices_df: pd.DataFrame, selected_cols: list[str], title: str = "Normalised Adjusted Share Prices (Base = 100)") -> go.Figure:
    """Normalise selected stocks + Nifty 50 to 100 on the first available date in the filtered range."""
    fig = go.Figure()
    palette = [NAVY, TEAL, CORAL, AMBER, "#2563EB", "#7C3AED", "#059669", "#EA580C", "#475569", "#0284C7"]
    for idx, col in enumerate(selected_cols):
        if col not in prices_df.columns:
            continue
        s = prices_df[col].dropna()
        if s.empty or s.iloc[0] == 0:
            continue
        norm = (s / s.iloc[0]) * 100.0
        is_mkt = col == "Nifty 50"
        fig.add_trace(
            go.Scatter(
                x=norm.index,
                y=norm.values,
                mode="lines",
                name=col,
                line=dict(
                    color="#334155" if is_mkt else palette[idx % len(palette)],
                    width=2.4 if is_mkt else 1.8,
                    dash="dash" if is_mkt else "solid",
                ),
                hovertemplate=f"<b>{col}</b><br>%{{x|%d %b %Y}}: %{{y:.1f}}<extra></extra>",
            )
        )
    return apply_terminal_theme(fig, title, "Date", "Index (Base = 100)", height=420)


def chart_adjusted_prices(prices_df: pd.DataFrame, bank: str) -> go.Figure:
    """Single-bank adjusted close price trend chart."""
    fig = go.Figure()
    if bank in prices_df.columns:
        s = prices_df[bank].dropna()
        fig.add_trace(
            go.Scatter(
                x=s.index,
                y=s.values,
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(13, 148, 136, 0.08)",
                line=dict(color=NAVY, width=2),
                name=bank,
                hovertemplate=f"<b>{bank}</b><br>%{{x|%d %b %Y}}: ₹%{{y:,.2f}}<extra></extra>",
            )
        )
    return apply_terminal_theme(fig, f"{bank} — Adjusted Daily Closing Price (INR)", "Date", "Adjusted Close (₹)", height=360, show_legend=False)


def chart_bank_car_bar(car_df: pd.DataFrame, col: str = "CAR_m11", title: str = "Average CAR[−1,+1] by Bank") -> go.Figure:
    """Horizontal ranked bar chart of mean CAR by bank, coloured by sector."""
    agg = (
        car_df.dropna(subset=[col])
        .groupby(["Bank", "Sector"], as_index=False)
        .agg(Mean_CAR=(col, lambda s: s.mean() * 100.0), Events=("Event_Date", "nunique"))
        .sort_values("Mean_CAR", ascending=True)
    )
    fig = go.Figure(
        go.Bar(
            x=agg["Mean_CAR"],
            y=agg["Bank"],
            orientation="h",
            marker_color=[SECTOR_COLORS.get(s, SLATE) for s in agg["Sector"]],
            customdata=np.stack([agg["Sector"], agg["Events"]], axis=-1),
            hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>Mean CAR: %{x:+.3f}%<br>Events: %{customdata[1]}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="#64748B")
    height = max(360, 22 * len(agg) + 100)
    apply_terminal_theme(fig, title, "Mean CAR (%)", "", height=height, show_legend=False)
    fig.update_layout(hovermode="closest", margin=dict(l=165, r=24, t=50, b=45))
    return fig


def chart_daily_returns_boxplot(returns_df: pd.DataFrame, selected_cols: list[str]) -> go.Figure:
    """Distribution of daily simple returns (%) without extreme outlier clutter."""
    fig = go.Figure()
    for col in selected_cols:
        if col not in returns_df.columns:
            continue
        vals = (returns_df[col].dropna() * 100.0)
        fig.add_trace(
            go.Box(
                y=vals,
                name=col,
                boxpoints=False,
                marker_color="#334155" if col == "Nifty 50" else TEAL,
                line=dict(width=1.4),
            )
        )
    fig.add_hline(y=0, line_width=1, line_color="#94A3B8")
    apply_terminal_theme(fig, "Daily Adjusted Return Distribution (%) — IQR View", "", "Daily Return (%)", height=390, show_legend=False)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(tickangle=-30)
    return fig


def chart_casa_bar(bank_meta: pd.DataFrame) -> go.Figure:
    """Ranked FY24 CASA snapshot bar chart colored by PSB vs Private."""
    df = bank_meta.sort_values("CASA_Ratio_Pct", ascending=True).copy()
    fig = go.Figure(
        go.Bar(
            x=df["CASA_Ratio_Pct"],
            y=df["Bank"],
            orientation="h",
            marker_color=[SECTOR_COLORS.get(s, SLATE) for s in df["Sector"]],
            customdata=np.stack([df["Sector"], df["CASA_AsOf"], df["Audit_Status"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]})<br>FY24 CASA: %{x:.2f}%"
                "<br>As of: %{customdata[1]}<br>Audit: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    mean_val = df["CASA_Ratio_Pct"].mean()
    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color=AMBER,
        annotation_text=f"Mean: {mean_val:.1f}%",
        annotation_position="top",
        annotation_yshift=8,
        annotation_font_color=AMBER,
    )
    height = max(420, 22 * len(df) + 100)
    apply_terminal_theme(fig, "FY24 CASA Ratio Snapshot (31 Mar 2024)", "CASA Ratio (%)", "", height=height, show_legend=False)
    fig.update_layout(hovermode="closest", margin=dict(l=175, r=24, t=64, b=45))
    return fig


def chart_casa_vs_car_scatter(car_df: pd.DataFrame, col: str = "CAR_m11") -> go.Figure:
    """Scatter plot of fixed FY24 CASA ratio vs bank-level mean CAR with linear trend line."""
    agg = (
        car_df.dropna(subset=[col, "CASA_Ratio_Pct"])
        .groupby(["Bank", "Sector", "CASA_Ratio_Pct"], as_index=False)
        .agg(Mean_CAR_pct=(col, lambda s: s.mean() * 100.0), Events=("Event_Date", "nunique"))
    )
    fig = px.scatter(
        agg,
        x="CASA_Ratio_Pct",
        y="Mean_CAR_pct",
        color="Sector",
        text="Bank",
        color_discrete_map=SECTOR_COLORS,
        hover_data={"Events": True, "CASA_Ratio_Pct": ":.2f", "Mean_CAR_pct": ":.3f"},
        labels={"CASA_Ratio_Pct": "FY24 CASA Ratio (%)", "Mean_CAR_pct": "Mean CAR[−1,+1] (%)"},
    )
    fig.update_traces(textposition="top center", textfont=dict(size=9.5, color=SLATE), marker=dict(size=10, opacity=0.88))
    # Simple OLS visual trend line
    if len(agg) >= 3:
        m, b = np.polyfit(agg["CASA_Ratio_Pct"], agg["Mean_CAR_pct"], 1)
        xs = np.linspace(agg["CASA_Ratio_Pct"].min(), agg["CASA_Ratio_Pct"].max(), 50)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=m * xs + b,
                mode="lines",
                name=f"Linear fit (slope={m:+.4f})",
                line=dict(color=AMBER, width=1.8, dash="dash"),
            )
        )
    fig.add_hline(y=0, line_width=1, line_color="#CBD5E1")
    apply_terminal_theme(fig, "FY24 CASA Ratio vs Mean Bank CAR[−1,+1] (Association Only)", "FY24 CASA Ratio (%)", "Mean CAR[−1,+1] (%)", height=450)
    fig.update_layout(hovermode="closest")
    return fig


def chart_residuals_vs_fitted(ols_model) -> go.Figure:
    """Residual versus fitted diagnostic scatter plot for M4/M5 OLS."""
    fitted = ols_model.fittedvalues * 100.0
    resid = ols_model.resid * 100.0
    fig = go.Figure(
        go.Scatter(
            x=fitted,
            y=resid,
            mode="markers",
            marker=dict(color=NAVY, size=6.5, opacity=0.52),
            hovertemplate="Fitted: %{x:.3f}%<br>Residual: %{y:.3f}%<extra></extra>",
            name="Residual",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=CORAL, line_width=1.4)
    apply_terminal_theme(fig, "OLS Diagnostics: Residuals vs Fitted Values (CAR[−1,+1])", "Fitted CAR (%)", "Residual (%)", height=360, show_legend=False)
    fig.update_layout(hovermode="closest")
    return fig


def chart_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Interactive correlation matrix heatmap for daily adjusted returns."""
    fig = go.Figure(
        go.Heatmap(
            z=corr_df.values,
            x=corr_df.columns,
            y=corr_df.index,
            colorscale="RdBu_r",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr_df.values, 2),
            texttemplate="%{text:.2f}" if len(corr_df) <= 15 else None,
            textfont=dict(size=9),
            hovertemplate="%{y} vs %{x}<br>Corr: %{z:.3f}<extra></extra>",
        )
    )
    height = max(440, 22 * len(corr_df) + 120)
    apply_terminal_theme(fig, "Daily Adjusted Return Correlation Matrix", "", "", height=height, show_legend=False)
    fig.update_layout(hovermode="closest", margin=dict(l=145, r=24, t=54, b=110))
    fig.update_xaxes(tickangle=-45)
    return fig


def chart_sector_comparison_bars(car_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing PSB vs Private mean CAR[-1,+1] and CAR[0,+5] by decision."""
    rows = []
    for dec in ["Hike", "Cut", "Hold"]:
        for sec in ["PSB", "Private"]:
            sub = car_df[(car_df["Decision"] == dec) & (car_df["Sector"] == sec)]
            if sub.empty:
                continue
            rows.append({
                "Decision": dec,
                "Sector": sec,
                "CAR_m11_pct": sub["CAR_m11"].mean() * 100.0,
                "CAR_05_pct": sub["CAR_05"].mean() * 100.0,
            })
    df = pd.DataFrame(rows)
    fig = go.Figure()
    for sec in ["PSB", "Private"]:
        sub = df[df["Sector"] == sec]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                x=sub["Decision"],
                y=sub["CAR_m11_pct"],
                name=f"{sec} CAR[−1,+1]",
                marker_color=SECTOR_COLORS[sec],
                hovertemplate="<b>" + sec + "</b> · %{x}<br>CAR[−1,+1]: %{y:+.3f}%<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_width=1, line_color="#64748B")
    apply_terminal_theme(fig, "PSB vs Private: Mean CAR[−1,+1] by Policy Decision", "Decision Type", "Mean CAR[−1,+1] (%)", height=380)
    fig.update_layout(barmode="group", hovermode="closest")
    return fig
