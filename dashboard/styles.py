"""Power BI / Institutional Light-BI styling with crisp dark-blue accents, built for both Phone and PC."""

from __future__ import annotations

import plotly.graph_objects as go

# Crisp high-contrast palette (no heavy dark-blue wall; readable even in bright sunlight on mobile)
NAVY = "#0B2545"         # Deep dark blue (primary headings, PSB series, accents)
BLUE = "#1D4ED8"         # Analytical slate-blue accent
TEAL = "#0F766E"         # Positive / Cut / Private accent
GREEN = "#15803D"        # Gain / Outperform
RED = "#B91C1C"          # Hike / Decline / Negative
AMBER = "#B45309"        # Hold / Caution
SLATE = "#475569"        # Secondary text
MUTED = "#64748B"        # Labels
BORDER = "#DCE3EC"       # Crisp card hairline
BG = "#F3F6FA"           # Light neutral Power BI canvas
CARD_BG = "#FFFFFF"      # Pure white elevated card
TEXT = "#0F172A"         # High-contrast ink

DECISION_COLORS = {
    "Hike": RED,
    "Cut": TEAL,
    "Hold": AMBER,
}

SECTOR_COLORS = {
    "PSB": NAVY,
    "Private": "#0EA5A4",
    "Nifty 50": "#475569",
}

# Mobile-safe Plotly config: prevents accidental pinch/scroll zoom traps on phones!
# Hover / tap tooltips stay 100% interactive.
MOBILE_SAFE_CONFIG = {
    "displayModeBar": False,
    "scrollZoom": False,
    "doubleClick": False,
    "responsive": True,
}

STYLE_VERSION = "2.1"

BI_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0F172A;
}

.stApp {
    background-color: #F3F6FA;
}

.block-container {
    padding-top: 3.15rem;
    padding-bottom: 2rem;
    padding-left: 1.25rem;
    padding-right: 1.25rem;
    max-width: 1440px;
}

/* Clean compact top header bar — NO massive dark-blue banner */
.exec-header {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-top: 4px solid #0B2545;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 1px 3px rgba(11, 37, 69, 0.05);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.exec-title-wrap h1 {
    font-size: 1.28rem;
    font-weight: 700;
    color: #0B2545;
    margin: 0;
    line-height: 1.2;
    letter-spacing: -0.01em;
}
.exec-title-wrap p {
    font-size: 0.8rem;
    color: #475569;
    margin: 0.18rem 0 0 0;
}
.exec-meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
}
.meta-chip {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.71rem;
    font-weight: 500;
    background: #EEF2F7;
    color: #0B2545;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 0.2rem 0.52rem;
    white-space: nowrap;
}
.meta-chip.accent {
    background: #0B2545;
    color: #FFFFFF;
    border-color: #0B2545;
}

/* Responsive CSS KPI Grid: 4 cols on PC, crisp 2x2 on Phone! */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
    margin-bottom: 0.8rem;
}
.kpi-tile {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-left: 4px solid #0B2545;
    border-radius: 8px;
    padding: 0.72rem 0.88rem;
    box-shadow: 0 1px 2px rgba(11, 37, 69, 0.04);
}
.kpi-tile.teal { border-left-color: #0F766E; }
.kpi-tile.red { border-left-color: #B91C1C; }
.kpi-tile.amber { border-left-color: #B45309; }
.kpi-tile.blue { border-left-color: #1D4ED8; }
.kpi-lbl {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    margin-bottom: 0.2rem;
}
.kpi-val {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.28rem;
    font-weight: 600;
    color: #0F172A;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}
.kpi-sub {
    font-size: 0.71rem;
    color: #475569;
    margin-top: 0.18rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Clear-cut takeaway strip */
.insight-bar {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #1D4ED8;
    border-radius: 8px;
    padding: 0.62rem 0.9rem;
    font-size: 0.83rem;
    color: #1E293B;
    margin: 0.35rem 0 0.75rem 0;
    line-height: 1.45;
}
.insight-bar strong { color: #0B2545; }

.caution-bar {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #B45309;
    border-radius: 8px;
    padding: 0.6rem 0.9rem;
    font-size: 0.8rem;
    color: #78350F;
    margin: 0.35rem 0 0.75rem 0;
}

/* Section title */
.sec-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #0B2545;
    margin: 0.45rem 0 0.2rem 0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}
.sec-desc {
    font-size: 0.79rem;
    color: #64748B;
    margin: 0 0 0.55rem 0;
}

/* Clean BI tab navigation strip (top-level, touch friendly) */
[data-testid="stRadio"] > div[role="radiogroup"] {
    gap: 0.35rem;
    flex-wrap: wrap;
}
[data-testid="stTabs"] button[role="tab"] {
    font-size: 0.82rem;
    font-weight: 600;
    color: #475569;
    padding: 0.45rem 0.85rem;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #0B2545;
    border-bottom-color: #0B2545 !important;
}

/* Subtle cards for Plotly containers */
[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-radius: 10px;
    padding: 0.25rem 0.35rem 0.1rem 0.35rem;
    box-shadow: 0 1px 2px rgba(11, 37, 69, 0.04);
}

/* Clean buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 7px;
    font-weight: 600;
    font-size: 0.8rem;
    border: 1px solid #CBD5E1;
    color: #0B2545;
    background: #FFFFFF;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #0B2545;
    background: #EEF2F7;
    color: #0B2545;
}

/* Status pills (understated) */
.badge-pill {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.71rem;
    font-weight: 600;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
}
.pill-pass { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
.pill-pending { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.pill-fail { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }

/* Compact footer */
.bi-footer {
    border-top: 1px solid #DCE3EC;
    margin-top: 1.5rem;
    padding-top: 0.65rem;
    font-size: 0.74rem;
    color: #64748B;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.4rem;
}

/* Mobile-first responsive adjustments */
@media (max-width: 768px) {
    .block-container {
        padding-top: 3.1rem;
        padding-left: 0.65rem;
        padding-right: 0.65rem;
    }
    .exec-header {
        padding: 0.72rem 0.85rem;
    }
    .exec-title-wrap h1 {
        font-size: 1.06rem;
    }
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.48rem;
    }
    .kpi-tile {
        padding: 0.58rem 0.7rem;
    }
    .kpi-val {
        font-size: 1.06rem;
    }
    .kpi-lbl {
        font-size: 0.62rem;
    }
    .kpi-sub {
        font-size: 0.66rem;
    }
    .meta-chip {
        font-size: 0.65rem;
        padding: 0.16rem 0.44rem;
    }
}
</style>
"""


def apply_bi_theme(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 360,
    show_legend: bool = True,
    horizontal_legend_top: bool = True,
    lock_zoom: bool = True,
) -> go.Figure:
    """Apply crisp Power-BI-inspired light theme with zero overlap and mobile scroll safety."""
    top_margin = 68 if (title and show_legend and horizontal_legend_top) else (46 if title else 22)
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Inter, sans-serif", size=13.5, color=NAVY),
            x=0.01,
            xanchor="left",
            y=0.96,
        ),
        font=dict(family="Inter, sans-serif", size=11.5, color=TEXT),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        height=height,
        margin=dict(l=46, r=18, t=top_margin, b=46),
        hovermode="closest",
        dragmode=False if lock_zoom else "zoom",
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=10.8, color=SLATE),
        ),
        xaxis=dict(
            title=dict(text=xaxis_title, font=dict(size=11, color=SLATE)),
            showgrid=True,
            gridcolor="#EEF2F7",
            linecolor=BORDER,
            zeroline=False,
            fixedrange=lock_zoom,
            tickfont=dict(size=10.5, color=SLATE),
        ),
        yaxis=dict(
            title=dict(text=yaxis_title, font=dict(size=11, color=SLATE)),
            showgrid=True,
            gridcolor="#E2E8F0",
            linecolor=BORDER,
            zeroline=True,
            zerolinecolor="#CBD5E1",
            fixedrange=lock_zoom,
            tickfont=dict(size=10.5, color=SLATE),
        ),
    )
    return fig


# Backward-compatibility alias to prevent ImportError during hot reloads
TERMINAL_CSS = BI_CSS
