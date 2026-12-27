"""Institutional financial terminal styling and Plotly layout helpers."""

from __future__ import annotations

import plotly.graph_objects as go

# Institutional palette
NAVY = "#0F2942"
NAVY_MID = "#1E4266"
TEAL = "#0D9488"
TEAL_LIGHT = "#CCFBF1"
CORAL = "#BE123C"
AMBER = "#B45309"
SLATE = "#475569"
SLATE_LIGHT = "#94A3B8"
BORDER = "#E2E8F0"
BG = "#F4F6F9"
CARD_BG = "#FFFFFF"
TEXT = "#0F172A"

DECISION_COLORS = {
    "Hike": CORAL,
    "Cut": TEAL,
    "Hold": AMBER,
}

SECTOR_COLORS = {
    "PSB": NAVY,
    "Private": TEAL,
    "Nifty 50": "#64748B",
}

TERMINAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0F172A;
}

.stApp {
    background-color: #F4F6F9;
}

/* Main container spacing */
.block-container {
    padding-top: 3.5rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1F33 0%, #0F2942 100%);
    border-right: 1px solid #1E3A5F;
}
[data-testid="stSidebar"] * {
    color: #E2E8F0;
}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] .stMarkdown p {
    color: #CBD5E1;
    font-size: 0.84rem;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] > div,
[data-testid="stSidebar"] .stDateInput input {
    background-color: #FFFFFF !important;
    border-color: #CBD5E1 !important;
    color: #0F172A !important;
}
[data-testid="stSidebar"] .stDateInput input,
[data-testid="stSidebar"] [data-baseweb="input"] input,
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] svg {
    color: #0F172A !important;
    fill: #0F172A !important;
}
[data-testid="stSidebar"] [data-baseweb="tag"] {
    background-color: #0F2942 !important;
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] [data-baseweb="tag"] span,
[data-testid="stSidebar"] [data-baseweb="tag"] svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}
[data-testid="stSidebar"] .stButton > button {
    background-color: #0D9488;
    color: #FFFFFF;
    border: none;
    font-weight: 600;
    border-radius: 6px;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #0F766E;
    color: #FFFFFF;
}
[data-testid="stSidebar"] hr {
    border-color: #1E3A5F;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #0F2942 0%, #15385A 65%, #0D4B5E 100%);
    border-radius: 12px;
    padding: 1.4rem 1.8rem;
    color: #FFFFFF;
    margin-bottom: 1.15rem;
    box-shadow: 0 4px 16px rgba(15, 41, 66, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.08);
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #5EEAD4;
    margin-bottom: 0.35rem;
}
.hero-title {
    font-size: 1.55rem;
    font-weight: 700;
    line-height: 1.2;
    margin: 0 0 0.35rem 0;
    color: #FFFFFF;
}
.hero-subtitle {
    font-size: 0.9rem;
    color: #CBD5E1;
    margin: 0;
    max-width: 920px;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.85rem;
}
.term-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    background: rgba(255, 255, 255, 0.1);
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #F1F5F9;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
}
.term-badge-teal {
    background: rgba(13, 148, 136, 0.28);
    border-color: rgba(94, 234, 212, 0.45);
    color: #CCFBF1;
}

/* KPI Cards */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #0F2942;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    height: 100%;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.kpi-card:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
}
.kpi-card.teal { border-top-color: #0D9488; }
.kpi-card.coral { border-top-color: #BE123C; }
.kpi-card.amber { border-top-color: #B45309; }
.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.5rem;
    font-weight: 600;
    color: #0F172A;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}
.kpi-delta {
    font-size: 0.76rem;
    color: #475569;
    margin-top: 0.28rem;
}

/* Section Headers */
.section-header {
    border-left: 4px solid #0D9488;
    padding-left: 0.75rem;
    margin: 0.4rem 0 0.85rem 0;
}
.section-header h3 {
    font-size: 1.1rem;
    font-weight: 700;
    color: #0F2942;
    margin: 0;
}
.section-header p {
    font-size: 0.83rem;
    color: #64748B;
    margin: 0.15rem 0 0 0;
}

/* Panel card wrapper */
.info-panel {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.callout-note {
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-left: 4px solid #0D9488;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.84rem;
    color: #134E4A;
    margin: 0.6rem 0;
}
.callout-warn {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #B45309;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.84rem;
    color: #78350F;
    margin: 0.6rem 0;
}

/* Status pills */
.status-pill {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.status-pass { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
.status-pending { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.status-fail { background: #FFE4E6; color: #9F1239; border: 1px solid #FDA4AF; }

/* Metric tabular formatting */
[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    overflow: hidden;
}

/* Footer */
.terminal-footer {
    border-top: 1px solid #E2E8F0;
    margin-top: 2rem;
    padding-top: 0.85rem;
    font-size: 0.76rem;
    color: #64748B;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}

/* Mobile responsiveness */
@media (max-width: 768px) {
    .hero-title { font-size: 1.25rem; }
    .kpi-value { font-size: 1.22rem; }
    .block-container { padding-left: 0.85rem; padding-right: 0.85rem; }
}
</style>
"""


def apply_terminal_theme(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 410,
    show_legend: bool = True,
) -> go.Figure:
    """Apply clean institutional research terminal styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(family="Inter, sans-serif", size=14.2, color=NAVY), x=0.01, y=0.97),
        font=dict(family="Inter, sans-serif", size=12, color=TEXT),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        height=height,
        margin=dict(l=52, r=24, t=78 if (title and show_legend) else (52 if title else 28), b=50),
        hovermode="x unified",
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0.0)",
            font=dict(size=11.2),
        ),
        xaxis=dict(
            title=xaxis_title,
            showgrid=True,
            gridcolor="#F1F5F9",
            linecolor=BORDER,
            zeroline=False,
            tickfont=dict(size=11, color=SLATE),
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor="#E2E8F0",
            linecolor=BORDER,
            zeroline=True,
            zerolinecolor="#CBD5E1",
            tickfont=dict(size=11, color=SLATE),
        ),
    )
    return fig
