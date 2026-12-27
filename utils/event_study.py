"""Core quantitative event-study, regression, diagnostics, and factor-model engine (M2–M5).

Preserves the exact research methodology of the original academic notebook while fixing the
trading-calendar NaN return alignment defect (computing returns directly on the valid Nifty 50
exchange calendar so missing/extra bank-only rows never create artificial NaNs in Nifty returns).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups

from utils.constants import (
    BANKS,
    BUDGET_DATES,
    CASA_COMMON_CUTOFF,
    EST_END_OFFSET,
    EST_START_OFFSET,
    EVENT_RELATIVE_DAYS,
    MARKET_LABEL,
    MIN_ESTIMATION_OBS,
    NOTABLE_EVENT_DATES,
    PRIMARY_CAR_DAYS,
    ROBUST_CAR_DAYS,
)


@dataclass
class StudyResults:
    """Container holding every computed table and fitted model across M2–M5."""

    prices_raw: pd.DataFrame
    prices_clean: pd.DataFrame
    returns: pd.DataFrame
    trading_calendar: pd.DatetimeIndex
    active_banks: list[str]
    bank_metadata: pd.DataFrame
    cleaning_log: pd.DataFrame
    price_descriptives: pd.DataFrame
    return_descriptives: pd.DataFrame
    missing_return_summary: pd.DataFrame
    correlation_matrix: pd.DataFrame
    rbi_raw: pd.DataFrame
    rbi_events: pd.DataFrame
    abnormal_returns_df: pd.DataFrame
    car_df: pd.DataFrame
    skipped_df: pd.DataFrame
    aar_summary: pd.DataFrame
    event_level_car: pd.DataFrame
    car_ttest_table: pd.DataFrame
    ols_data: pd.DataFrame
    ols_model: Any
    ols_hc1: Any
    ols_summary_table: pd.DataFrame
    ols_hc1_table: pd.DataFrame
    specific_events_table: pd.DataFrame
    event_index_table: pd.DataFrame
    m5_data: pd.DataFrame
    window_summary: pd.DataFrame
    m5_event_pairs: pd.DataFrame
    paired_test_result: pd.DataFrame
    robust_05_model: Any
    robust_05_hc1: Any
    robust_05_results: pd.DataFrame
    vif_table: pd.DataFrame
    holdout_result: pd.DataFrame
    two_way_cluster_table: pd.DataFrame
    ff_car_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    ff_decision_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    ff_loadings_mean: pd.DataFrame = field(default_factory=pd.DataFrame)
    ff4_ols_hc1: Any = None
    ff_info: dict[str, Any] = field(default_factory=dict)
    bank_availability_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    data_cutoff: str = ""
    non_nifty_dates_count: int = 0


def build_bank_availability(
    prices_clean: pd.DataFrame,
    car_df: pd.DataFrame,
    rbi_events: pd.DataFrame,
    bank_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize data availability, listing date, and event coverage for all 31 banks."""
    total_eligible = int(rbi_events["Has_Estimation_History"].sum()) if not rbi_events.empty else 0
    rows = []
    meta_idx = bank_metadata.set_index("Bank")
    for bank, ticker in BANKS.items():
        if bank in prices_clean.columns and prices_clean[bank].notna().any():
            s = prices_clean[bank].dropna()
            first_dt = s.index.min().date().isoformat()
            last_dt = s.index.max().date().isoformat()
            valid_prices = int(len(s))
            missing_prices = int(prices_clean[bank].isna().sum())
            ev_count = int(car_df.loc[car_df["Bank"] == bank, "Event_Date"].nunique()) if not car_df.empty else 0
            primary_count = int(car_df.loc[car_df["Bank"] == bank, "CAR_m11"].notna().sum()) if not car_df.empty else 0
            status = "Full Coverage" if ev_count == total_eligible else (
                "Partial History (Post-2016 Listing / Gaps)" if ev_count > 0 else "Insufficient History"
            )
        else:
            first_dt, last_dt = "N/A", "N/A"
            valid_prices, missing_prices, ev_count, primary_count = 0, int(len(prices_clean)), 0, 0
            status = "Unavailable on Yahoo Finance"

        sector = meta_idx.at[bank, "Sector"] if bank in meta_idx.index else ("PSB" if bank in list(BANKS.keys())[:12] else "Private")
        sub_cat = meta_idx.at[bank, "Sub_Category"] if bank in meta_idx.index else ""
        rows.append({
            "Bank": bank,
            "Ticker": ticker,
            "Sector": sector,
            "Sub_Category": sub_cat,
            "First_Price_Date": first_dt,
            "Last_Price_Date": last_dt,
            "Valid_Price_Days": valid_prices,
            "Missing_On_Nifty_Calendar": missing_prices,
            "Events_With_CAR": ev_count,
            "Primary_CAR_Obs": primary_count,
            "Availability_Status": status,
        })
    return pd.DataFrame(rows)


def compute_returns_on_nifty_calendar(prices_raw: pd.DataFrame, active_banks: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex, int, pd.DataFrame]:
    """Mask non-positive prices, restrict to valid Nifty 50 sessions, and compute aligned daily returns."""
    prices_clean = prices_raw.mask(prices_raw <= 0)
    nifty_valid_mask = prices_clean[MARKET_LABEL].notna()
    trading_calendar = pd.DatetimeIndex(prices_clean.index[nifty_valid_mask]).sort_values().unique()
    non_nifty_dates_count = int((~nifty_valid_mask).sum())

    # Audit correction: compute pct_change strictly on the canonical Nifty trading calendar
    # so bank-only sessions or missing Nifty quotes do not insert NaN gaps into Nifty returns.
    prices_on_calendar = prices_clean.reindex(trading_calendar)
    returns = prices_on_calendar.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    returns_raw_union = prices_raw.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    cleaning_log = pd.DataFrame([
        {
            "Metric": "Raw downloaded price-matrix rows",
            "Before": int(len(prices_raw)),
            "After": int(len(prices_on_calendar)),
            "Rows_Dropped": non_nifty_dates_count,
            "Action": "Keep only valid Nifty 50 sessions as the canonical exchange calendar (fixes 119-pair NaN bug).",
        },
        {
            "Metric": "Non-positive price cells",
            "Before": int((prices_raw <= 0).sum().sum()),
            "After": int((prices_on_calendar <= 0).sum().sum()),
            "Rows_Dropped": 0,
            "Action": "Convert invalid <=0 price cells to missing without deleting the trading date.",
        },
        {
            "Metric": "Missing price cells (on Nifty calendar)",
            "Before": int(prices_raw.isna().sum().sum()),
            "After": int(prices_on_calendar.isna().sum().sum()),
            "Rows_Dropped": 0,
            "Action": "Retain missing cells; bank/event-specific checks handle post-2016 listings & incomplete pairs.",
        },
        {
            "Metric": "Missing Nifty 50 daily returns (post-day-0)",
            "Before": int(returns_raw_union[MARKET_LABEL].iloc[1:].isna().sum()),
            "After": int(returns[MARKET_LABEL].iloc[1:].isna().sum()),
            "Rows_Dropped": 0,
            "Action": "Canonical Nifty calendar eliminates artificial internal NaN returns.",
        },
        {
            "Metric": "Missing daily-return cells (all instruments)",
            "Before": int(returns_raw_union.isna().sum().sum()),
            "After": int(returns.isna().sum().sum()),
            "Rows_Dropped": 0,
            "Action": "Bank-event estimation requires all 120 complete return pairs in [-130, -11].",
        },
    ])
    return prices_on_calendar, returns, trading_calendar, non_nifty_dates_count, cleaning_log


def _fast_ols(X_no_const: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact OLS with intercept via lstsq; returns (params_with_const, r_squared)."""
    ones = np.ones((len(y), 1), dtype=float)
    X = np.hstack([ones, X_no_const])
    params, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ params
    ss_res = float(np.dot(resid, resid))
    y_centered = y - float(np.mean(y))
    ss_tot = float(np.dot(y_centered, y_centered))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")
    return params, r2


def run_market_model_event_study(
    rbi_events: pd.DataFrame,
    returns: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    active_banks: list[str],
    bank_metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Estimate bank-event market models over [-130, -11] (exactly 120 sessions) and compute AR/CAR."""
    ar_records: list[dict[str, Any]] = []
    car_records: list[dict[str, Any]] = []
    skipped_records: list[dict[str, Any]] = []

    meta_idx = bank_metadata.set_index("Bank")
    bank_meta_cache = {
        b: (str(meta_idx.at[b, "Sector"]), int(meta_idx.at[b, "Is_PSB"]), float(meta_idx.at[b, "CASA_Ratio_Pct"]))
        for b in active_banks
    }
    mkt_arr = returns[MARKET_LABEL].to_numpy(dtype=float)
    bank_arrs = {b: returns[b].to_numpy(dtype=float) for b in active_banks}
    n_cal = len(trading_calendar)

    for _, event in rbi_events.iterrows():
        t = int(event["Aligned_Index"])
        event_date = pd.Timestamp(event["Date"])
        aligned_date = pd.Timestamp(event["Aligned_Date"])
        decision = str(event["Decision"])
        repo_chg = float(event["Repo_Change_bps"])
        repo_after = float(event["Repo_Rate_After"])
        stance = event.get("Policy_Stance", "")

        if t < abs(EST_START_OFFSET):
            skipped_records.append({
                "Date": event_date,
                "Bank": "ALL",
                "Reason": f"Fewer than {abs(EST_START_OFFSET)} pre-event trading sessions",
            })
            continue

        e_start = t + EST_START_OFFSET
        e_end = t + EST_END_OFFSET + 1  # -130 through -11 inclusive = 120 sessions
        rm_est = mkt_arr[e_start:e_end]
        rel_idx_pairs = [(rel, t + rel) for rel in EVENT_RELATIVE_DAYS if 0 <= t + rel < n_cal]

        for bank in active_banks:
            rb_arr = bank_arrs[bank]
            rs_est = rb_arr[e_start:e_end]
            valid_mask = np.isfinite(rs_est) & np.isfinite(rm_est)
            n_est = int(valid_mask.sum())

            if n_est != MIN_ESTIMATION_OBS:
                skipped_records.append({
                    "Date": event_date,
                    "Bank": bank,
                    "Reason": f"Only {n_est} complete estimation pairs; required {MIN_ESTIMATION_OBS}",
                })
                continue

            params, r2 = _fast_ols(rm_est[valid_mask, None], rs_est[valid_mask])
            alpha_hat = float(params[0])
            beta_hat = float(params[1])
            sector, is_psb, casa_pct = bank_meta_cache[bank]

            ar_for_bank: dict[int, float] = {}
            for rel, pos in rel_idx_pairs:
                r_s = rb_arr[pos]
                r_m = mkt_arr[pos]
                if np.isfinite(r_s) and np.isfinite(r_m):
                    ar_val = float(r_s - (alpha_hat + beta_hat * r_m))
                    ar_for_bank[rel] = ar_val
                    ar_records.append({
                        "Event_Date": event_date,
                        "Aligned_Date": aligned_date,
                        "Decision": decision,
                        "Repo_Change_bps": repo_chg,
                        "Bank": bank,
                        "Sector": sector,
                        "Relative_Day": rel,
                        "AR": ar_val,
                        "Alpha_Market_Model": alpha_hat,
                        "Beta_Market_Model": beta_hat,
                        "Estimation_N": n_est,
                    })

            primary_complete = all(d in ar_for_bank for d in PRIMARY_CAR_DAYS)
            robust_complete = all(d in ar_for_bank for d in ROBUST_CAR_DAYS)
            chart_complete = all(d in ar_for_bank for d in EVENT_RELATIVE_DAYS)

            if primary_complete or robust_complete:
                car_records.append({
                    "Event_Date": event_date,
                    "Aligned_Date": aligned_date,
                    "Decision": decision,
                    "Repo_Change_bps": repo_chg,
                    "Repo_Rate_After": repo_after,
                    "Policy_Stance": stance,
                    "Bank": bank,
                    "Sector": sector,
                    "Is_PSB": is_psb,
                    "CASA_Ratio_Pct": casa_pct,
                    "CAR_m11": float(sum(ar_for_bank[d] for d in PRIMARY_CAR_DAYS)) if primary_complete else np.nan,
                    "CAR_05": float(sum(ar_for_bank[d] for d in ROBUST_CAR_DAYS)) if robust_complete else np.nan,
                    "Estimation_N": n_est,
                    "Complete_AAR_Window": chart_complete,
                    "Alpha_Market_Model": alpha_hat,
                    "Beta_Market_Model": beta_hat,
                    "Est_R2": r2,
                })

    return pd.DataFrame(ar_records), pd.DataFrame(car_records), pd.DataFrame(skipped_records)


def compute_aar_summary(abnormal_returns_df: pd.DataFrame, car_df: pd.DataFrame) -> pd.DataFrame:
    """Compute equal-weighted event-level AAR across [-10, +10] by policy decision."""
    if abnormal_returns_df.empty or car_df.empty:
        return pd.DataFrame(columns=["Decision", "Relative_Day", "AAR", "N_Events"])
    aar_source = abnormal_returns_df.merge(
        car_df.loc[car_df["Complete_AAR_Window"], ["Event_Date", "Bank"]].drop_duplicates(),
        on=["Event_Date", "Bank"],
        how="inner",
    )
    if aar_source.empty:
        return pd.DataFrame(columns=["Decision", "Relative_Day", "AAR", "N_Events"])
    event_day_ar = aar_source.groupby(["Event_Date", "Decision", "Relative_Day"], as_index=False).agg(
        Event_Average_AR=("AR", "mean")
    )
    return event_day_ar.groupby(["Decision", "Relative_Day"], as_index=False).agg(
        AAR=("Event_Average_AR", "mean"),
        N_Events=("Event_Date", "nunique"),
    )


def compute_decision_ttests(car_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate bank CARs within each event first, then run one-sample t-tests vs 0 by decision."""
    event_level_car = (
        car_df.dropna(subset=["CAR_m11"])
        .groupby(["Event_Date", "Decision"], as_index=False)
        .agg(Event_Mean_CAR=("CAR_m11", "mean"), Banks_In_Event=("Bank", "nunique"))
    )
    rows = []
    for decision in ["Hike", "Cut", "Hold"]:
        x = event_level_car.loc[event_level_car["Decision"] == decision, "Event_Mean_CAR"].dropna()
        if len(x) >= 2:
            t_res = stats.ttest_1samp(x, popmean=0.0, nan_policy="omit")
            t_stat, p_val = float(t_res.statistic), float(t_res.pvalue)
        else:
            t_stat, p_val = np.nan, np.nan
        rows.append({
            "Decision": decision,
            "N_Events": int(len(x)),
            "Mean_CAR_pct": float(x.mean() * 100) if len(x) else np.nan,
            "Median_CAR_pct": float(x.median() * 100) if len(x) else np.nan,
            "Std_CAR_pct": float(x.std(ddof=1) * 100) if len(x) >= 2 else np.nan,
            "t_stat_vs_zero": t_stat,
            "p_value_two_sided": p_val,
        })
    return event_level_car, pd.DataFrame(rows)


def run_fama_french_extension(
    rbi_events: pd.DataFrame,
    returns: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    active_banks: list[str],
    bank_metadata: pd.DataFrame,
    ff_raw: pd.DataFrame | None,
    ff_info: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Any, dict[str, Any]]:
    """Run Fama-French 3-Factor and Carhart 4-Factor event-study extension (M4.5)."""
    info = dict(ff_info or {})
    if ff_raw is None or ff_raw.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None, info

    ff_daily = ff_raw.reindex(trading_calendar)
    valid_ff = ff_daily.dropna(subset=["MF", "SMB", "HML", "WML", "RF"])
    info["aligned_sessions"] = int(len(valid_ff))
    if not valid_ff.empty:
        info["aligned_min"] = valid_ff.index.min().date().isoformat()
        info["aligned_max"] = valid_ff.index.max().date().isoformat()

    meta_idx = bank_metadata.set_index("Bank")
    bank_meta_cache = {
        b: (str(meta_idx.at[b, "Sector"]), int(meta_idx.at[b, "Is_PSB"]), float(meta_idx.at[b, "CASA_Ratio_Pct"]))
        for b in active_banks
    }
    ff_mat = ff_daily[["MF", "SMB", "HML", "WML", "RF"]].to_numpy(dtype=float)
    bank_arrs = {b: returns[b].to_numpy(dtype=float) for b in active_banks}
    n_cal = len(trading_calendar)

    ff_records = []
    for _, event in rbi_events.iterrows():
        t = int(event["Aligned_Index"])
        event_date = pd.Timestamp(event["Date"])
        if t < abs(EST_START_OFFSET) or t + 1 >= n_cal:
            continue
        e_start = t + EST_START_OFFSET
        e_end = t + EST_END_OFFSET + 1
        w_start = t - 1
        w_end = t + 2

        ff_est = ff_mat[e_start:e_end]
        ff_win = ff_mat[w_start:w_end]
        ff_est_ok = np.all(np.isfinite(ff_est), axis=1)
        if ff_est_ok.sum() < 100 or not np.all(np.isfinite(ff_win)):
            continue

        for bank in active_banks:
            rb_arr = bank_arrs[bank]
            r_est = rb_arr[e_start:e_end]
            r_win = rb_arr[w_start:w_end]
            if not np.all(np.isfinite(r_win)):
                continue
            valid = ff_est_ok & np.isfinite(r_est)
            n_est = int(valid.sum())
            if n_est < 100:
                continue

            y_est = r_est[valid] - ff_est[valid, 4]
            y_win = r_win - ff_win[:, 4]
            X3_est = ff_est[valid, :3]
            X4_est = ff_est[valid, :4]
            X3_win = ff_win[:, :3]
            X4_win = ff_win[:, :4]

            p3, r2_ff3 = _fast_ols(X3_est, y_est)
            p4, r2_ff4 = _fast_ols(X4_est, y_est)
            ar3 = y_win - (p3[0] + X3_win @ p3[1:])
            ar4 = y_win - (p4[0] + X4_win @ p4[1:])

            sector, is_psb, casa_pct = bank_meta_cache[bank]
            ff_records.append({
                "Event_Date": event_date,
                "Decision": str(event["Decision"]),
                "Repo_Change_bps": float(event["Repo_Change_bps"]),
                "Bank": bank,
                "Sector": sector,
                "Is_PSB": is_psb,
                "CASA_Ratio_Pct": casa_pct,
                "Estimation_N": n_est,
                "CAR_FF3_m11": float(ar3.sum()),
                "CAR_FF4_m11": float(ar4.sum()),
                "Beta_MKT_FF4": float(p4[1]),
                "Loading_SMB": float(p4[2]),
                "Loading_HML": float(p4[3]),
                "Loading_WML": float(p4[4]),
                "R2_FF3": r2_ff3,
                "R2_FF4": r2_ff4,
            })

    ff_car_df = pd.DataFrame(ff_records)
    if ff_car_df.empty:
        return ff_car_df, pd.DataFrame(), pd.DataFrame(), None, info

    ff_event_means = ff_car_df.groupby(["Event_Date", "Decision"], as_index=False)[["CAR_FF3_m11", "CAR_FF4_m11"]].mean()
    ff_rows = []
    for dec in ["Hike", "Cut", "Hold"]:
        sub = ff_event_means[ff_event_means["Decision"] == dec]
        if len(sub) > 1:
            t3, p3 = stats.ttest_1samp(sub["CAR_FF3_m11"], 0.0)
            t4, p4 = stats.ttest_1samp(sub["CAR_FF4_m11"], 0.0)
            ff_rows.append({
                "Decision": dec,
                "Events": int(len(sub)),
                "Mean_CAR_FF3_pct": float(sub["CAR_FF3_m11"].mean() * 100),
                "t_stat_FF3": float(t3),
                "p_val_FF3": float(p3),
                "Mean_CAR_FF4_pct": float(sub["CAR_FF4_m11"].mean() * 100),
                "t_stat_FF4": float(t4),
                "p_val_FF4": float(p4),
            })
    ff_decision_summary = pd.DataFrame(ff_rows)
    ff_loadings_mean = (
        ff_car_df[["Beta_MKT_FF4", "Loading_SMB", "Loading_HML", "Loading_WML"]]
        .mean()
        .to_frame("Mean_Loading")
    )

    ff_ols_data = ff_car_df[ff_car_df["Event_Date"] >= CASA_COMMON_CUTOFF].dropna(
        subset=["CAR_FF4_m11", "Repo_Change_bps", "Is_PSB", "CASA_Ratio_Pct"]
    ).copy()
    ff4_ols_hc1 = None
    if len(ff_ols_data) > 4:
        ff4_ols_hc1 = smf.ols("CAR_FF4_m11 ~ Repo_Change_bps + Is_PSB + CASA_Ratio_Pct", data=ff_ols_data).fit(cov_type="HC1")

    return ff_car_df, ff_decision_summary, ff_loadings_mean, ff4_ols_hc1, info


def run_full_study(
    rbi_raw: pd.DataFrame,
    prices_raw: pd.DataFrame,
    bank_metadata_all: pd.DataFrame,
    ff_raw: pd.DataFrame | None = None,
    ff_info: dict[str, Any] | None = None,
) -> StudyResults:
    """Execute the complete M2–M5 quantitative pipeline from raw inputs."""
    active_banks = [b for b in BANKS if b in prices_raw.columns and prices_raw[b].notna().sum() > 250]
    if len(active_banks) < 5:
        raise RuntimeError(f"Only {len(active_banks)} active banks available; insufficient for event study.")

    prices_clean, returns, trading_calendar, non_nifty_count, cleaning_log = compute_returns_on_nifty_calendar(
        prices_raw, active_banks
    )

    asset_cols = active_banks + [MARKET_LABEL]
    price_desc = prices_clean[asset_cols].describe().T
    return_desc = returns[asset_cols].describe().T
    missing_ret = returns[asset_cols].isna().sum().rename("Missing_Returns").to_frame()
    missing_ret["Valid_Returns"] = returns[asset_cols].notna().sum()
    missing_ret["Missing_%"] = 100 * missing_ret["Missing_Returns"] / len(returns)

    correlation_matrix = returns[asset_cols].corr(min_periods=250)

    # Align RBI events to canonical Nifty trading calendar
    cutoff_ts = trading_calendar.max()
    rbi_events = rbi_raw.loc[rbi_raw["Date"] <= cutoff_ts].copy().sort_values("Date").reset_index(drop=True)
    rbi_events["Aligned_Date"] = [
        trading_calendar[trading_calendar.searchsorted(d)]
        if trading_calendar.searchsorted(d) < len(trading_calendar)
        else pd.NaT
        for d in rbi_events["Date"]
    ]
    rbi_events = rbi_events.dropna(subset=["Aligned_Date"]).copy()
    rbi_events["Aligned_Index"] = [int(trading_calendar.get_loc(d)) for d in rbi_events["Aligned_Date"]]
    rbi_events["Estimation_Start"] = [trading_calendar[i + EST_START_OFFSET] if i >= abs(EST_START_OFFSET) else pd.NaT for i in rbi_events["Aligned_Index"]]
    rbi_events["Estimation_End"] = [trading_calendar[i + EST_END_OFFSET] if i >= abs(EST_START_OFFSET) else pd.NaT for i in rbi_events["Aligned_Index"]]
    rbi_events["Primary_Window_Start"] = [trading_calendar[i - 1] if i >= 1 else pd.NaT for i in rbi_events["Aligned_Index"]]
    rbi_events["Primary_Window_End"] = [trading_calendar[i + 1] if i + 1 < len(trading_calendar) else pd.NaT for i in rbi_events["Aligned_Index"]]
    rbi_events["Has_Estimation_History"] = rbi_events["Aligned_Index"] >= abs(EST_START_OFFSET)
    rbi_events["Has_Primary_Window"] = rbi_events["Aligned_Index"] + 1 < len(trading_calendar)
    rbi_events["Shifted_To_Next_Session"] = rbi_events["Date"] != rbi_events["Aligned_Date"]

    bank_metadata = bank_metadata_all[bank_metadata_all["Bank"].isin(active_banks)].copy().reset_index(drop=True)

    # M4.1 Market Model & CAR
    abnormal_returns_df, car_df, skipped_df = run_market_model_event_study(
        rbi_events, returns, trading_calendar, active_banks, bank_metadata
    )
    if car_df.empty:
        raise RuntimeError("No valid bank-event CAR observations computed.")

    # M4.2 AAR
    aar_summary = compute_aar_summary(abnormal_returns_df, car_df)

    # M4.3 Event-level t-tests
    event_level_car, car_ttest_table = compute_decision_ttests(car_df)

    # M4.4 Baseline Cross-sectional OLS (post-2024-07-01 CASA consistency)
    ols_data = car_df.loc[car_df["Event_Date"] >= CASA_COMMON_CUTOFF].dropna(
        subset=["CAR_m11", "Repo_Change_bps", "Is_PSB", "CASA_Ratio_Pct"]
    ).copy()
    formula = "CAR_m11 ~ Repo_Change_bps + Is_PSB + CASA_Ratio_Pct"
    ols_model = smf.ols(formula, data=ols_data).fit()
    ols_hc1 = ols_model.get_robustcov_results(cov_type="HC1")

    ols_summary_table = pd.DataFrame({
        "Term": ols_model.params.index,
        "Coefficient": ols_model.params.to_numpy(),
        "Std_Error": ols_model.bse.to_numpy(),
        "t_stat": ols_model.tvalues.to_numpy(),
        "p_value": ols_model.pvalues.to_numpy(),
        "CI_lower": ols_model.conf_int()[0].to_numpy(),
        "CI_upper": ols_model.conf_int()[1].to_numpy(),
    })
    ols_hc1_table = pd.DataFrame({
        "Term": ols_model.params.index,
        "Coefficient": ols_model.params.to_numpy(),
        "HC1_Std_Error": np.asarray(ols_hc1.bse),
        "HC1_t_stat": np.asarray(ols_hc1.tvalues),
        "HC1_p_value": np.asarray(ols_hc1.pvalues),
        "CI_lower": np.asarray(ols_hc1.conf_int())[:, 0],
        "CI_upper": np.asarray(ols_hc1.conf_int())[:, 1],
    })

    # M4.5 Notable events table
    specific_events_table = (
        car_df[car_df["Event_Date"].isin(NOTABLE_EVENT_DATES)]
        .groupby(["Event_Date", "Decision", "Repo_Change_bps", "Repo_Rate_After"], as_index=False)
        .agg(
            Banks=("Bank", "nunique"),
            Mean_CAR_m11_pct=("CAR_m11", lambda s: s.mean() * 100),
            Mean_CAR_05_pct=("CAR_05", lambda s: s.mean() * 100),
        )
        .sort_values("Event_Date")
        .reset_index(drop=True)
    )

    # M5.1 Union Budget and overlapping RBI event screen on [t-1, t+5]
    event_index_table = rbi_events[["Date", "Aligned_Date", "Aligned_Index", "Decision"]].drop_duplicates("Date").copy()
    event_index_table["Has_Robust_Window"] = event_index_table["Aligned_Index"].apply(
        lambda i: int(i) >= 1 and int(i) + 5 < len(trading_calendar)
    )
    budget_aligned_indices = {
        int(trading_calendar.searchsorted(d))
        for d in BUDGET_DATES
        if trading_calendar.searchsorted(d) < len(trading_calendar)
    }
    event_index_table["Budget_Overlap"] = event_index_table["Aligned_Index"].apply(
        lambda t: any((int(t) - 1) <= j <= (int(t) + 5) for j in budget_aligned_indices)
    )
    event_index_table["Budget_Within_5_Pre_Sessions"] = event_index_table["Aligned_Index"].apply(
        lambda t: any((int(t) - 6) <= j <= (int(t) - 2) for j in budget_aligned_indices)
    )
    idxs = event_index_table["Aligned_Index"].astype(int).tolist()
    event_index_table["RBI_Event_Overlap"] = [
        any(j != i and max(ti - 1, tj - 1) <= min(ti + 5, tj + 5) for j, tj in enumerate(idxs))
        for i, ti in enumerate(idxs)
    ]
    event_index_table["M5_Retained"] = (
        event_index_table["Has_Robust_Window"]
        & ~event_index_table["Budget_Overlap"]
        & ~event_index_table["RBI_Event_Overlap"]
    )

    m5_dates = set(event_index_table.loc[event_index_table["M5_Retained"], "Date"])
    m5_data = car_df[car_df["Event_Date"].isin(m5_dates)].dropna(subset=["CAR_m11", "CAR_05"]).copy()

    # M5.2 Window comparison & paired t-test
    window_summary = pd.DataFrame({
        "Window": ["CAR[-1,+1]", "CAR[0,+5]"],
        "N_bank_event": [len(m5_data), len(m5_data)],
        "Mean_CAR_pct": [m5_data["CAR_m11"].mean() * 100, m5_data["CAR_05"].mean() * 100],
        "Median_CAR_pct": [m5_data["CAR_m11"].median() * 100, m5_data["CAR_05"].median() * 100],
        "Std_CAR_pct": [m5_data["CAR_m11"].std(ddof=1) * 100, m5_data["CAR_05"].std(ddof=1) * 100],
    })
    m5_event_pairs = (
        m5_data.groupby("Event_Date", as_index=False)
        .agg(CAR_m11=("CAR_m11", "mean"), CAR_05=("CAR_05", "mean"), Banks_In_Event=("Bank", "nunique"))
    )
    m5_event_pairs["Difference_05_minus_m11"] = m5_event_pairs["CAR_05"] - m5_event_pairs["CAR_m11"]

    if len(m5_event_pairs) >= 2:
        paired = stats.ttest_rel(m5_event_pairs["CAR_05"], m5_event_pairs["CAR_m11"], nan_policy="omit")
        diff = m5_event_pairs["Difference_05_minus_m11"].dropna()
        mean_diff_pct = float(diff.mean() * 100)
        se_diff = float(stats.sem(diff) * 100)
        crit = float(stats.t.ppf(0.975, df=len(diff) - 1))
        paired_test_result = pd.DataFrame([{
            "N_policy_events": int(len(m5_event_pairs)),
            "Mean_event_difference_pct": mean_diff_pct,
            "95pct_CI_lower": mean_diff_pct - crit * se_diff,
            "95pct_CI_upper": mean_diff_pct + crit * se_diff,
            "t_statistic": float(paired.statistic),
            "p_value_two_sided": float(paired.pvalue),
        }])
    else:
        paired_test_result = pd.DataFrame([{"Status": "Fewer than 2 screened RBI events."}])

    # M5.2 Robustness CAR[0,+5] OLS HC1
    m5_reg_data = m5_data.loc[m5_data["Event_Date"] >= CASA_COMMON_CUTOFF].copy()
    if len(m5_reg_data) > 4:
        robust_05_model = smf.ols("CAR_05 ~ Repo_Change_bps + Is_PSB + CASA_Ratio_Pct", data=m5_reg_data).fit()
        robust_05_hc1 = robust_05_model.get_robustcov_results(cov_type="HC1")
        robust_05_results = pd.DataFrame({
            "Term": robust_05_model.params.index,
            "Coefficient": robust_05_model.params.to_numpy(),
            "HC1_Std_Error": np.asarray(robust_05_hc1.bse),
            "HC1_t_stat": np.asarray(robust_05_hc1.tvalues),
            "HC1_p_value": np.asarray(robust_05_hc1.pvalues),
        })
    else:
        robust_05_model = None
        robust_05_hc1 = None
        robust_05_results = pd.DataFrame([{"Status": "Insufficient post-cutoff observations."}])

    # M5.4 VIF (with constant included, matching notebook convention, plus clean non-const note)
    X_vif = ols_data[["Repo_Change_bps", "Is_PSB", "CASA_Ratio_Pct"]].astype(float)
    X_vif_const = sm.add_constant(X_vif, has_constant="add")
    vif_table = pd.DataFrame({
        "Variable": X_vif_const.columns,
        "VIF": [float(variance_inflation_factor(X_vif_const.values, i)) for i in range(X_vif_const.shape[1])],
    })

    # M5.5 Chronological hold-out R-squared (80/20 split by Event_Date)
    unique_events = np.array(sorted(ols_data["Event_Date"].dropna().unique()))
    if len(unique_events) >= 5:
        split_at = min(max(2, int(np.floor(0.80 * len(unique_events)))), len(unique_events) - 1)
        train_events = set(unique_events[:split_at])
        test_events = set(unique_events[split_at:])
        train_df = ols_data[ols_data["Event_Date"].isin(train_events)].copy()
        test_df = ols_data[ols_data["Event_Date"].isin(test_events)].copy()
        holdout_model = smf.ols(formula, data=train_df).fit()
        test_pred = holdout_model.predict(test_df)
        ss_tot = float(np.sum((test_df["CAR_m11"] - test_df["CAR_m11"].mean()) ** 2))
        ss_res = float(np.sum((test_df["CAR_m11"] - test_pred) ** 2))
        test_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
        holdout_result = pd.DataFrame([{
            "Train_events": int(len(train_events)),
            "Test_events": int(len(test_events)),
            "Train_bank_event_rows": int(len(train_df)),
            "Test_bank_event_rows": int(len(test_df)),
            "Train_R2": float(holdout_model.rsquared),
            "Holdout_R2": test_r2,
            "Train_End": pd.Timestamp(max(train_events)).date().isoformat(),
            "Test_Start": pd.Timestamp(min(test_events)).date().isoformat(),
        }])
    else:
        holdout_result = pd.DataFrame([{"Status": "Not enough distinct events for 80/20 chronological split."}])

    # M5.6 Two-way clustered SE sensitivity (bank x event date)
    try:
        bank_codes = pd.Categorical(ols_data["Bank"]).codes
        event_codes = pd.Categorical(ols_data["Event_Date"]).codes
        cov_both, _, _ = cov_cluster_2groups(ols_model, bank_codes, event_codes)
        cluster_var = np.diag(cov_both)
        raw_neg_diag = bool(np.any(cluster_var < 0))
        clustered_se = np.sqrt(np.clip(cluster_var, a_min=0.0, a_max=None))
        coefs = ols_model.params.to_numpy(dtype=float)
        z_vals = np.divide(coefs, clustered_se, out=np.full_like(coefs, np.nan), where=clustered_se > 0)
        p_vals = 2 * stats.norm.sf(np.abs(z_vals))
        two_way_cluster_table = pd.DataFrame({
            "Term": ols_model.params.index,
            "Coefficient": coefs,
            "Two_way_cluster_SE": clustered_se,
            "z_stat_normal_approx": z_vals,
            "p_value_normal_approx": p_vals,
            "Negative_Variance_Clipped": [bool(v < 0) for v in cluster_var],
        })
        if raw_neg_diag:
            two_way_cluster_table["Note"] = "Cameron-Gelbach-Miller finite-sample negative diagonal clipped to 0."
    except Exception as exc:
        two_way_cluster_table = pd.DataFrame([{"Status": f"Two-way clustering unavailable: {exc}"}])

    # M4.5 Fama-French 3-factor / Carhart 4-factor
    ff_car_df, ff_decision_summary, ff_loadings_mean, ff4_ols_hc1, ff_info_out = run_fama_french_extension(
        rbi_events, returns, trading_calendar, active_banks, bank_metadata, ff_raw, ff_info
    )

    # Full 31-bank availability table
    bank_availability_df = build_bank_availability(prices_clean, car_df, rbi_events, bank_metadata_all)

    return StudyResults(
        prices_raw=prices_raw,
        prices_clean=prices_clean,
        returns=returns,
        trading_calendar=trading_calendar,
        active_banks=active_banks,
        bank_metadata=bank_metadata,
        cleaning_log=cleaning_log,
        price_descriptives=price_desc,
        return_descriptives=return_desc,
        missing_return_summary=missing_ret,
        correlation_matrix=correlation_matrix,
        rbi_raw=rbi_raw,
        rbi_events=rbi_events,
        abnormal_returns_df=abnormal_returns_df,
        car_df=car_df,
        skipped_df=skipped_df,
        aar_summary=aar_summary,
        event_level_car=event_level_car,
        car_ttest_table=car_ttest_table,
        ols_data=ols_data,
        ols_model=ols_model,
        ols_hc1=ols_hc1,
        ols_summary_table=ols_summary_table,
        ols_hc1_table=ols_hc1_table,
        specific_events_table=specific_events_table,
        event_index_table=event_index_table,
        m5_data=m5_data,
        window_summary=window_summary,
        m5_event_pairs=m5_event_pairs,
        paired_test_result=paired_test_result,
        robust_05_model=robust_05_model,
        robust_05_hc1=robust_05_hc1,
        robust_05_results=robust_05_results,
        vif_table=vif_table,
        holdout_result=holdout_result,
        two_way_cluster_table=two_way_cluster_table,
        ff_car_df=ff_car_df,
        ff_decision_summary=ff_decision_summary,
        ff_loadings_mean=ff_loadings_mean,
        ff4_ols_hc1=ff4_ols_hc1,
        ff_info=ff_info_out,
        bank_availability_df=bank_availability_df,
        data_cutoff=prices_clean.index.max().date().isoformat(),
        non_nifty_dates_count=non_nifty_count,
    )
