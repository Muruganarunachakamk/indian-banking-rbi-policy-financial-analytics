"""Unique, mobile-safe interactive Plotly visualizations (Power BI executive style)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard.styles import (
    AMBER,
    BLUE,
    DECISION_COLORS,
    GREEN,
    NAVY,
    RED,
    SECTOR_COLORS,
    SLATE,
    TEAL,
    apply_bi_theme,
)


def chart_repo_rate_history(rbi_df: pd.DataFrame) -> go.Figure:
    """Clean step chart of RBI repo rate with Hike/Cut/Hold decision markers."""
    df = rbi_df.sort_values("Date").copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Repo_Rate_After"],
            mode="lines",
            line=dict(color=NAVY, width=2.4, shape="hv"),
            name="Repo Rate",
            fill="tozeroy",
            fillcolor="rgba(11, 37, 69, 0.05)",
            hovertemplate="<b>%{x|%d %b %Y}</b><br>Repo: %{y:.2f}%<extra></extra>",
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
                    size=9 if decision != "Hold" else 5,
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
    y_min = max(0, float(df["Repo_Rate_After"].min()) - 0.6)
    y_max = float(df["Repo_Rate_After"].max()) + 0.6
    apply_bi_theme(fig, "RBI Policy Repo Rate & Decisions", "", "Rate (%)", height=320)
    fig.update_yaxes(range=[y_min, y_max])
    return fig


def chart_decision_donut(rbi_df: pd.DataFrame) -> go.Figure:
    """Clean executive donut chart for Hike vs Cut vs Hold (much crisper on phone than narrow bars)."""
    counts = rbi_df["Decision"].value_counts().reindex(["Hike", "Cut", "Hold"], fill_value=0)
    labels = list(counts.index)
    vals = [int(counts[k]) for k in labels]
    total = sum(vals)
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=vals,
            hole=0.58,
            marker=dict(colors=[DECISION_COLORS[k] for k in labels], line=dict(color="#FFFFFF", width=2)),
            textinfo="label+value",
            textfont=dict(size=12, color="#0F172A"),
            hovertemplate="<b>%{label}</b><br>%{value} meetings (%{percent})<extra></extra>",
            sort=False,
        )
    )
    fig.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:10px;color:#64748B'>Events</span>",
        x=0.5, y=0.5, showarrow=False, font=dict(size=17, color=NAVY),
    )
    apply_bi_theme(fig, "MPC Decision Mix", "", "", height=320, show_legend=False)
    fig.update_layout(margin=dict(l=14, r=14, t=44, b=16))
    return fig


def chart_event_impact_heatmap(car_df: pd.DataFrame, max_events: int = 12, col: str = "CAR_m11") -> go.Figure:
    """UNIQUE VISUAL: Matrix heatmap of Bank × Recent RBI MPC Announcements (instant winner/laggard scan)."""
    df = car_df.dropna(subset=[col]).copy()
    if df.empty:
        return apply_bi_theme(go.Figure(), "Bank × RBI Event Heatmap (No data)", "", "", height=320)

    recent_dates = sorted(df["Event_Date"].unique())[-max_events:]
    sub = df[df["Event_Date"].isin(recent_dates)].copy()
    sub["Event_Label"] = sub.apply(
        lambda r: f"{r['Event_Date'].strftime('%b %y')}\n{r['Repo_Change_bps']:+.0f}bp", axis=1
    )
    # Sort labels chronologically
    label_order = (
        sub[["Event_Date", "Event_Label"]].drop_duplicates().sort_values("Event_Date")["Event_Label"].tolist()
    )
    piv = sub.pivot_table(index="Bank", columns="Event_Label", values=col, aggfunc="mean") * 100.0
    piv = piv.reindex(columns=label_order)
    # Order banks by average CAR descending
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=True).index]

    fig = go.Figure(
        go.Heatmap(
            z=piv.values,
            x=piv.columns,
            y=piv.index,
            colorscale=[[0.0, RED], [0.5, "#F8FAFC"], [1.0, TEAL]],
            zmid=0,
            zmin=-6,
            zmax=6,
            colorbar=dict(title=dict(text="CAR %", font=dict(size=10)), thickness=12, len=0.8),
            hovertemplate="<b>%{y}</b><br>%{x}<br>CAR: %{z:+.2f}%<extra></extra>",
        )
    )
    height = max(390, 20 * len(piv) + 110)
    apply_bi_theme(fig, f"Bank × MPC Reaction Matrix (Latest {len(label_order)} Events, %)", "", "", height=height, show_legend=False)
    fig.update_layout(margin=dict(l=155, r=18, t=48, b=60))
    fig.update_xaxes(tickfont=dict(size=9.5), side="bottom")
    fig.update_yaxes(tickfont=dict(size=10))
    return fig


def chart_risk_reaction_quadrant(car_df: pd.DataFrame) -> go.Figure:
    """UNIQUE VISUAL: Market Beta vs Mean CAR[-1,+1] quadrant bubble chart (size = FY24 CASA %)."""
    agg = (
        car_df.dropna(subset=["CAR_m11", "Beta_Market_Model"])
        .groupby(["Bank", "Sector", "CASA_Ratio_Pct"], as_index=False)
        .agg(
            Mean_CAR_pct=("CAR_m11", lambda s: s.mean() * 100.0),
            Mean_Beta=("Beta_Market_Model", "mean"),
            Events=("Event_Date", "nunique"),
        )
    )
    if agg.empty:
        return apply_bi_theme(go.Figure(), "Risk vs Reaction Quadrant", "Beta", "Mean CAR (%)", height=360)

    fig = go.Figure()
    for sec in ["PSB", "Private"]:
        sub = agg[agg["Sector"] == sec]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["Mean_Beta"],
                y=sub["Mean_CAR_pct"],
                mode="markers+text",
                name=sec,
                text=sub["Bank"].apply(lambda n: n.replace(" Small Finance Bank", " SFB").replace(" Bank", "").replace("Mahindra ", "")),
                textposition="top center",
                textfont=dict(size=8.8, color=SLATE),
                marker=dict(
                    size=np.clip(sub["CASA_Ratio_Pct"] * 0.55, 10, 30),
                    color=SECTOR_COLORS[sec],
                    opacity=0.82,
                    line=dict(color="#FFFFFF", width=1.1),
                ),
                customdata=np.stack([sub["Bank"], sub["CASA_Ratio_Pct"], sub["Events"]], axis=-1),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (" + sec + ")"
                    "<br>Avg Beta: %{x:.2f}"
                    "<br>Avg CAR[−1,+1]: %{y:+.3f}%"
                    "<br>FY24 CASA: %{customdata[1]:.1f}% · %{customdata[2]} events<extra></extra>"
                ),
            )
        )
    avg_beta = float(agg["Mean_Beta"].mean())
    fig.add_vline(x=avg_beta, line_dash="dot", line_color="#94A3B8", annotation_text=f"Avg β={avg_beta:.2f}", annotation_position="top right", annotation_font_size=10)
    fig.add_hline(y=0, line_width=1, line_color="#94A3B8")
    apply_bi_theme(fig, "Market Sensitivity (Beta) vs Policy Reaction (Bubble = FY24 CASA %)", "Market Model Beta (vs Nifty 50)", "Mean CAR[−1,+1] (%)", height=410)
    return fig


def chart_psb_private_spread(car_df: pd.DataFrame) -> go.Figure:
    """UNIQUE VISUAL: Diverging spread bar chart showing (PSB − Private) CAR[-1,+1] per MPC event."""
    piv = (
        car_df.dropna(subset=["CAR_m11"])
        .groupby(["Event_Date", "Sector"], as_index=False)["CAR_m11"]
        .mean()
        .pivot(index="Event_Date", columns="Sector", values="CAR_m11")
    )
    if "PSB" not in piv.columns or "Private" not in piv.columns:
        return apply_bi_theme(go.Figure(), "Select both PSB and Private to view spread", "MPC Date", "Spread (%)", height=310, show_legend=False)

    spread = (piv["PSB"] - piv["Private"]).dropna() * 100.0
    colors = [NAVY if v >= 0 else "#0EA5A4" for v in spread.values]
    fig = go.Figure(
        go.Bar(
            x=spread.index,
            y=spread.values,
            marker_color=colors,
            hovertemplate="<b>%{x|%d %b %Y}</b><br>PSB − Private: %{y:+.2f} pp<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_width=1, line_color="#64748B")
    apply_bi_theme(fig, "PSB − Private Reaction Spread (Navy = PSB Lead · Teal = Private Lead)", "MPC Date", "CAR Spread (pp)", height=320, show_legend=False)
    return fig


def chart_aar_lines(aar_df: pd.DataFrame) -> go.Figure:
    """Average Abnormal Return (AAR) trajectory from day -10 to +10."""
    fig = go.Figure()
    if aar_df.empty:
        return apply_bi_theme(fig, "No AAR data for filter", "Relative Day", "AAR (%)", height=330)
    for decision in ["Hike", "Cut", "Hold"]:
        sub = aar_df[aar_df["Decision"] == decision].sort_values("Relative_Day")
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["Relative_Day"],
                y=sub["AAR"] * 100.0,
                mode="lines+markers",
                name=f"{decision} (n={int(sub['N_Events'].max())})",
                line=dict(color=DECISION_COLORS[decision], width=2.2),
                marker=dict(size=5.5),
                hovertemplate="<b>" + decision + "</b> | Day %{x:+d}<br>AAR: %{y:+.3f}%<extra></extra>",
            )
        )
    fig.add_vline(x=0, line_width=1.2, line_dash="dash", line_color=NAVY, annotation_text="Day 0", annotation_position="top right", annotation_font_size=10)
    fig.add_hline(y=0, line_width=1, line_color="#CBD5E1")
    apply_bi_theme(fig, "Average Abnormal Return Path (Day −10 to +10)", "Trading Day vs MPC", "AAR (%)", height=340)
    fig.update_xaxes(dtick=2, range=[-10.5, 10.5])
    return fig


def chart_car_by_decision(event_car_df: pd.DataFrame, col: str = "CAR_m11", title: str = "Event-Level CAR by Decision") -> go.Figure:
    """Clean box + jitter strip showing event-level CAR dispersion."""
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
                boxmean=True,
                boxpoints="all",
                jitter=0.35,
                pointpos=-1.5,
                hovertemplate="<b>" + decision + "</b><br>CAR: %{y:+.2f}%<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="#94A3B8")
    apply_bi_theme(fig, title, "", "CAR (%)", height=340, show_legend=False)
    return fig


def chart_cumulative_bps(rbi_df: pd.DataFrame) -> go.Figure:
    """Waterfall-style cumulative repo rate change (bps) across the sample."""
    df = rbi_df.sort_values("Date").copy()
    df["Cum_bps"] = df["Repo_Change_bps"].cumsum()
    fig = go.Figure(
        go.Bar(
            x=df["Date"],
            y=df["Repo_Change_bps"],
            marker_color=[RED if v > 0 else (TEAL if v < 0 else "#CBD5E1") for v in df["Repo_Change_bps"]],
            name="Step (bps)",
            hovertemplate="<b>%{x|%d %b %Y}</b><br>Move: %{y:+.0f} bps<extra></extra>",
        )
    )
    apply_bi_theme(fig, "Individual MPC Rate Moves (bps)", "", "Change (bps)", height=290, show_legend=False)
    fig.add_hline(y=0, line_width=1, line_color="#64748B")
    return fig


def chart_normalized_prices(prices_df: pd.DataFrame, selected_cols: list[str]) -> go.Figure:
    """Normalised adjusted close prices (Base = 100)."""
    fig = go.Figure()
    palette = [NAVY, "#0EA5A4", RED, AMBER, BLUE, "#7C3AED", GREEN, "#EA580C", "#0284C7", "#64748B"]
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
                line=dict(color="#475569" if is_mkt else palette[idx % len(palette)], width=2.2 if is_mkt else 1.8, dash="dash" if is_mkt else "solid"),
                hovertemplate=f"<b>{col}</b><br>%{{x|%d %b %Y}}: %{{y:.1f}}<extra></extra>",
            )
        )
    return apply_bi_theme(fig, "Normalised Price Performance (Start = 100)", "", "Index (100)", height=360)


def chart_bank_car_bar(car_df: pd.DataFrame, col: str = "CAR_m11", title: str = "Mean CAR[−1,+1] by Bank (%)") -> go.Figure:
    """Horizontal ranked CAR bar chart."""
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
            hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>CAR: %{x:+.3f}% · %{customdata[1]} events<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="#64748B")
    height = max(340, 20 * len(agg) + 85)
    apply_bi_theme(fig, title, "Mean CAR (%)", "", height=height, show_legend=False)
    fig.update_layout(margin=dict(l=155, r=18, t=46, b=42))
    return fig


def chart_casa_bar(bank_meta: pd.DataFrame) -> go.Figure:
    """Ranked FY24 CASA bar chart with clean mean annotation."""
    df = bank_meta.sort_values("CASA_Ratio_Pct", ascending=True).copy()
    fig = go.Figure(
        go.Bar(
            x=df["CASA_Ratio_Pct"],
            y=df["Bank"],
            orientation="h",
            marker_color=[SECTOR_COLORS.get(s, SLATE) for s in df["Sector"]],
            hovertemplate="<b>%{y}</b><br>FY24 CASA: %{x:.2f}%<extra></extra>",
        )
    )
    mean_val = float(df["CASA_Ratio_Pct"].mean())
    fig.add_vline(
        x=mean_val, line_dash="dash", line_color=AMBER,
        annotation_text=f"Mean {mean_val:.1f}%", annotation_position="top", annotation_yshift=6, annotation_font_color=AMBER, annotation_font_size=10.5,
    )
    height = max(380, 20 * len(df) + 95)
    apply_bi_theme(fig, "FY24 CASA Ratio by Bank (31 Mar 2024)", "CASA (%)", "", height=height, show_legend=False)
    fig.update_layout(margin=dict(l=155, r=18, t=58, b=42))
    return fig


def chart_casa_vs_car(car_df: pd.DataFrame) -> go.Figure:
    """Scatter of fixed FY24 CASA ratio vs bank mean CAR[-1,+1]."""
    agg = (
        car_df.dropna(subset=["CAR_m11", "CASA_Ratio_Pct"])
        .groupby(["Bank", "Sector", "CASA_Ratio_Pct"], as_index=False)
        .agg(Mean_CAR_pct=("CAR_m11", lambda s: s.mean() * 100.0), Events=("Event_Date", "nunique"))
    )
    fig = go.Figure()
    for sec in ["PSB", "Private"]:
        sub = agg[agg["Sector"] == sec]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["CASA_Ratio_Pct"],
                y=sub["Mean_CAR_pct"],
                mode="markers",
                name=sec,
                marker=dict(size=10.5, color=SECTOR_COLORS[sec], opacity=0.88, line=dict(color="#FFFFFF", width=1)),
                customdata=np.stack([sub["Bank"], sub["Events"]], axis=-1),
                hovertemplate="<b>%{customdata[0]}</b> (" + sec + ")<br>CASA: %{x:.2f}%<br>Mean CAR: %{y:+.3f}% · %{customdata[1]} events<extra></extra>",
            )
        )
    if len(agg) >= 3:
        m, b = np.polyfit(agg["CASA_Ratio_Pct"], agg["Mean_CAR_pct"], 1)
        xs = np.linspace(agg["CASA_Ratio_Pct"].min(), agg["CASA_Ratio_Pct"].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=m * xs + b, mode="lines", name=f"Trend (slope {m:+.4f})", line=dict(color=AMBER, dash="dash", width=1.8)))
    fig.add_hline(y=0, line_width=1, line_color="#CBD5E1")
    return apply_bi_theme(fig, "FY24 CASA % vs Mean CAR[−1,+1] (Association Only)", "FY24 CASA (%)", "Mean CAR (%)", height=360)


def chart_residuals_vs_fitted(ols_model) -> go.Figure:
    """Residuals vs fitted scatter plot for OLS diagnostics."""
    fig = go.Figure(
        go.Scatter(
            x=ols_model.fittedvalues * 100.0,
            y=ols_model.resid * 100.0,
            mode="markers",
            marker=dict(color=NAVY, size=5.5, opacity=0.5),
            hovertemplate="Fitted: %{x:.3f}%<br>Resid: %{y:+.3f}%<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=RED, line_width=1.3)
    return apply_bi_theme(fig, "Residuals vs Fitted (CAR[−1,+1])", "Fitted (%)", "Residual (%)", height=320, show_legend=False)


def chart_sector_grouped(car_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of PSB vs Private mean CAR[-1,+1] by decision."""
    fig = go.Figure()
    for sec in ["PSB", "Private"]:
        ys = []
        for dec in ["Hike", "Cut", "Hold"]:
            sub = car_df[(car_df["Sector"] == sec) & (car_df["Decision"] == dec)]["CAR_m11"]
            ys.append(float(sub.mean() * 100.0) if not sub.empty else 0.0)
        fig.add_trace(
            go.Bar(
                x=["Hike", "Cut", "Hold"],
                y=ys,
                name=sec,
                marker_color=SECTOR_COLORS[sec],
                text=[f"{v:+.2f}%" for v in ys],
                textposition="outside",
                textfont=dict(size=10.5),
                hovertemplate="<b>" + sec + "</b> · %{x}<br>Mean CAR: %{y:+.3f}%<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_width=1, line_color="#64748B")
    apply_bi_theme(fig, "PSB vs Private: Mean CAR[−1,+1] by Decision", "", "Mean CAR (%)", height=330)
    fig.update_layout(barmode="group")
    return fig
