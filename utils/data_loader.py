"""Cached data loading utilities for RBI MPC events, Yahoo Finance bank prices, and IIMA Fama-French factors.

Handles network failures, Yahoo Finance layout variations, missing tickers, and local CSV snapshot caching
gracefully without ever fabricating missing market observations.
"""

from __future__ import annotations

import base64
import json
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.constants import (
    BANKS,
    IIMA_FF_DAILY_URLS,
    LATEST_OFFICIAL_RBI_RECORD,
    MARKET_LABEL,
    MARKET_TICKER,
    PRICE_START,
    RBI_CSV_BASE64,
    RBI_DEC_2026_RELEASE,
    RBI_HISTORICAL_SOURCE,
    STANCE_CHANGES,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_rbi_policy_history() -> pd.DataFrame:
    """Decode embedded RBI MPC CSV, validate values, append official 4-Dec-2026 record, and attach stances."""
    rbi_raw = pd.read_csv(StringIO(base64.b64decode(RBI_CSV_BASE64).decode("utf-8")))
    rename_map = {
        "date": "Date",
        "Policy repo rate after the meeting": "Repo_Rate_After",
        "Change in the repo rate, basis points": "Repo_Change_bps",
        "SDF rate (the floor from April 2022)": "SDF_Rate",
        "Reverse repo rate (the floor until April 2022)": "Reverse_Repo_Rate",
        "MSF rate (the ceiling)": "MSF_Rate",
    }
    rbi_raw = rbi_raw.rename(columns=rename_map)
    required_cols = ["Date", "Repo_Rate_After", "Repo_Change_bps"]
    missing_cols = [c for c in required_cols if c not in rbi_raw.columns]
    if missing_cols:
        raise ValueError(f"RBI dataset missing required columns: {missing_cols}")

    rbi_raw["Date"] = pd.to_datetime(rbi_raw["Date"], errors="coerce")
    for col in ["Repo_Rate_After", "Repo_Change_bps", "SDF_Rate", "Reverse_Repo_Rate", "MSF_Rate"]:
        if col in rbi_raw.columns:
            rbi_raw[col] = pd.to_numeric(rbi_raw[col], errors="coerce")

    rbi_raw = rbi_raw.dropna(subset=required_cols).copy().sort_values("Date").reset_index(drop=True)

    # Append official 4 December 2026 decision if not present
    latest_dt = pd.Timestamp(LATEST_OFFICIAL_RBI_RECORD["Date"])
    if not (rbi_raw["Date"] == latest_dt).any():
        rbi_raw = pd.concat([rbi_raw, pd.DataFrame([LATEST_OFFICIAL_RBI_RECORD])], ignore_index=True)

    rbi_raw = rbi_raw.sort_values("Date").reset_index(drop=True)

    if rbi_raw["Date"].duplicated().any():
        dupes = rbi_raw.loc[rbi_raw["Date"].duplicated(keep=False), "Date"].dt.date.tolist()
        raise ValueError(f"Duplicate RBI announcement dates found: {dupes}")
    if (rbi_raw["Repo_Rate_After"] <= 0).any() or (rbi_raw["Repo_Change_bps"].abs() > 500).any():
        raise ValueError("Implausible repo-rate level or change found in RBI series.")

    rbi_raw["Decision"] = np.select(
        [rbi_raw["Repo_Change_bps"] > 0, rbi_raw["Repo_Change_bps"] < 0],
        ["Hike", "Cut"],
        default="Hold",
    )
    if "RBI_Source" not in rbi_raw.columns:
        rbi_raw["RBI_Source"] = np.nan
    rbi_raw["RBI_Source"] = rbi_raw["RBI_Source"].fillna(RBI_HISTORICAL_SOURCE)
    rbi_raw.loc[rbi_raw["Date"] == pd.Timestamp("2026-10-07"), "RBI_Source"] = (
        "https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid=63742"
    )
    rbi_raw.loc[rbi_raw["Date"] == latest_dt, "RBI_Source"] = RBI_DEC_2026_RELEASE

    # Carry forward explicitly documented policy stances
    stance_series = pd.Series(STANCE_CHANGES, name="Policy_Stance")
    stance_series.index = pd.to_datetime(stance_series.index)
    stance_series = stance_series.sort_index()
    rbi_raw["Policy_Stance"] = (
        stance_series.reindex(pd.DatetimeIndex(rbi_raw["Date"])).ffill().to_numpy()
    )
    rbi_raw["Policy_Stance"] = rbi_raw["Policy_Stance"].fillna("Not classified in supplied chronology")

    return rbi_raw


def extract_close_series(downloaded: pd.DataFrame | None, ticker: str) -> pd.Series:
    """Extract auto-adjusted Close series from supported yfinance column layouts."""
    if downloaded is None or downloaded.empty:
        return pd.Series(dtype=float, name=ticker)
    cols = downloaded.columns
    if isinstance(cols, pd.MultiIndex):
        for level in range(cols.nlevels):
            if ticker in cols.get_level_values(level):
                sub = downloaded.xs(ticker, axis=1, level=level, drop_level=True)
                if isinstance(sub, pd.DataFrame):
                    for candidate in ["Close", "Adj Close"]:
                        if candidate in sub.columns:
                            return sub[candidate].rename(ticker)
        for level in range(cols.nlevels):
            if "Close" in cols.get_level_values(level):
                sub = downloaded.xs("Close", axis=1, level=level, drop_level=True)
                if isinstance(sub, pd.DataFrame) and ticker in sub.columns:
                    return sub[ticker].rename(ticker)
    else:
        for candidate in ["Close", "Adj Close"]:
            if candidate in cols:
                return downloaded[candidate].rename(ticker)
    return pd.Series(dtype=float, name=ticker)


def download_or_load_prices(
    force_refresh: bool = False,
    min_obs_threshold: int = 250,
    cache_path: Path | None = None,
    meta_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load adjusted daily closing prices from local cache or download live via yfinance.

    Returns (prices_df, retrieval_info).
    """
    cache_file = cache_path or (DATA_DIR / "Bank_Stock_Prices_downloaded.csv")
    meta_file = meta_path or (DATA_DIR / "market_data_metadata.json")

    if not force_refresh and cache_file.exists():
        try:
            prices = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            prices.index = pd.to_datetime(prices.index)
            if prices.index.tz is not None:
                prices.index = prices.index.tz_localize(None)
            prices = prices.sort_index()
            prices = prices.loc[~prices.index.duplicated(keep="last")]
            prices = prices.apply(pd.to_numeric, errors="coerce")
            if MARKET_LABEL in prices.columns and len(prices) > min_obs_threshold:
                meta = {}
                if meta_file.exists():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}
                meta.setdefault("source", "Yahoo Finance via yfinance (cached local snapshot)")
                meta.setdefault("retrieved_at_ist", "Unknown (from cached CSV)")
                meta["load_mode"] = "cache"
                meta.setdefault("unavailable_tickers", [
                    {"Bank": b, "Ticker": t, "Reason": "Not present in cached snapshot"}
                    for b, t in BANKS.items() if b not in prices.columns
                ])
                return prices, meta
        except Exception:
            pass  # Fall through to live download

    # Live download via yfinance
    import yfinance as yf

    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    price_end_exclusive = (now_ist.date() + pd.Timedelta(days=1)).isoformat()
    tickers = list(BANKS.values()) + [MARKET_TICKER]
    errors: dict[str, str] = {}

    try:
        raw_prices = yf.download(
            tickers=tickers,
            start=PRICE_START,
            end=price_end_exclusive,
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=False,
        )
    except Exception as exc:
        raw_prices = pd.DataFrame()
        errors["__bulk__"] = str(exc)

    price_series: dict[str, pd.Series] = {}
    missing_tickers: list[tuple[str, str]] = []

    for label, ticker in BANKS.items():
        series = extract_close_series(raw_prices, ticker)
        if not series.empty and series.notna().sum() > min_obs_threshold:
            price_series[label] = series
        else:
            missing_tickers.append((label, ticker))

    market_series = extract_close_series(raw_prices, MARKET_TICKER)
    if market_series.empty or market_series.notna().sum() <= min_obs_threshold:
        missing_tickers.append((MARKET_LABEL, MARKET_TICKER))
    else:
        price_series[MARKET_LABEL] = market_series

    unavailable: list[dict[str, str]] = []
    for label, ticker in missing_tickers:
        try:
            single = yf.download(
                tickers=ticker,
                start=PRICE_START,
                end=price_end_exclusive,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            series = extract_close_series(single, ticker)
            if not series.empty and series.notna().sum() > min_obs_threshold:
                price_series[label] = series
            else:
                reason = f"Insufficient Yahoo Finance history (<= {min_obs_threshold} valid closes)"
                unavailable.append({"Bank": label, "Ticker": ticker, "Reason": reason})
        except Exception as exc:
            unavailable.append({"Bank": label, "Ticker": ticker, "Reason": f"Download error: {exc}"})

    if MARKET_LABEL not in price_series:
        raise RuntimeError(
            "Nifty 50 benchmark (^NSEI) could not be downloaded from Yahoo Finance and no cached snapshot is available."
        )

    prices = pd.concat(price_series.values(), axis=1)
    prices.columns = list(price_series.keys())
    prices.index = pd.to_datetime(prices.index)
    if prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)
    prices = prices.sort_index()
    prices = prices.loc[~prices.index.duplicated(keep="last")]
    prices = prices.apply(pd.to_numeric, errors="coerce")

    # Persist snapshot & metadata
    prices.to_csv(cache_file, index_label="Date")
    meta = {
        "source": "Yahoo Finance via yfinance (auto_adjust=True)",
        "price_start": PRICE_START,
        "price_end_exclusive": price_end_exclusive,
        "retrieved_at_ist": f"{now_ist:%Y-%m-%d %H:%M:%S %Z}",
        "data_cutoff": prices.index.max().date().isoformat(),
        "total_rows": int(len(prices)),
        "active_bank_count": int(sum(1 for b in BANKS if b in prices.columns)),
        "unavailable_tickers": unavailable,
        "bulk_error": errors.get("__bulk__"),
        "load_mode": "live",
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return prices, meta


def load_iima_ff_factors(
    force_refresh: bool = False,
    cache_path: Path | None = None,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Load IIM Ahmedabad Indian Fama-French & Momentum daily factor data (survivorship-bias adjusted).

    Returns (ff_df_in_decimals, info_dict). Returns (None, info_dict) if unavailable.
    """
    cache_file = cache_path or (DATA_DIR / "IIMA_FF_Daily_Factors.csv")
    meta_file = DATA_DIR / "iima_ff_metadata.json"

    if not force_refresh and cache_file.exists():
        try:
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            if len(df) > 100 and {"MF", "SMB", "HML", "WML", "RF"}.issubset(df.columns):
                info = {"source_url": "Cached local snapshot", "status": "loaded_cache", "rows": len(df)}
                if meta_file.exists():
                    try:
                        info.update(json.loads(meta_file.read_text(encoding="utf-8")))
                        info["status"] = "loaded_cache"
                    except Exception:
                        pass
                return df, info
        except Exception:
            pass

    errors = []
    for url in IIMA_FF_DAILY_URLS:
        try:
            raw = pd.read_csv(url)
            if raw.empty or len(raw.columns) < 5:
                continue
            raw.columns = [c.strip() for c in raw.columns]
            date_col = raw.columns[0]
            raw["Date"] = pd.to_datetime(raw[date_col], errors="coerce", format="mixed")
            raw = raw.dropna(subset=["Date"]).set_index("Date").sort_index()
            raw = raw.loc[~raw.index.duplicated(keep="last")]
            required = ["SMB", "HML", "WML", "MF", "RF"]
            if not set(required).issubset(raw.columns):
                continue
            out = pd.DataFrame(index=raw.index)
            for col in required:
                out[col] = pd.to_numeric(raw[col], errors="coerce") / 100.0
            out = out.dropna(subset=required)
            if len(out) < 100:
                continue
            out.to_csv(cache_file, index_label="Date")
            info = {
                "source_url": url,
                "status": "loaded_live",
                "rows": int(len(out)),
                "date_min": out.index.min().date().isoformat(),
                "date_max": out.index.max().date().isoformat(),
                "retrieved_at_ist": f"{pd.Timestamp.now(tz='Asia/Kolkata'):%Y-%m-%d %H:%M:%S %Z}",
            }
            meta_file.write_text(json.dumps(info, indent=2), encoding="utf-8")
            return out, info
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    return None, {
        "source_url": None,
        "status": "unavailable",
        "rows": 0,
        "errors": errors,
        "note": "IIMA Fama-French CSV could not be retrieved automatically; upload locally to enable FF3/FF4.",
    }
