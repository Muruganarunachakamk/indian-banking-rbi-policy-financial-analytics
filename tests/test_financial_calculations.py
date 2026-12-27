"""Automated pytest suite verifying critical financial calculations, data integrity, and M6 validation gates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from utils.ai_desk import (
    build_fact_pack,
    evaluate_human_signoff,
    validate_ai_response,
)
from utils.constants import (
    BANKS,
    CASA_COMMON_CUTOFF,
    EST_END_OFFSET,
    EST_START_OFFSET,
    MIN_ESTIMATION_OBS,
    get_bank_metadata_df,
)
from utils.data_loader import download_or_load_prices, load_iima_ff_factors, load_rbi_policy_history
from utils.event_study import run_full_study


@pytest.fixture(scope="module")
def study_bundle():
    rbi = load_rbi_policy_history()
    prices, meta = download_or_load_prices(force_refresh=False)
    ff, ff_info = load_iima_ff_factors(force_refresh=False)
    meta_df = get_bank_metadata_df([b for b in BANKS if b in prices.columns])
    results = run_full_study(rbi, prices, meta_df, ff_raw=ff, ff_info=ff_info)
    return rbi, prices, meta, results


def test_bank_universe_count_and_classification():
    assert len(BANKS) == 31
    assert len(set(BANKS.values())) == 31  # all unique NSE tickers
    meta = get_bank_metadata_df(list(BANKS.keys()))
    assert len(meta) == 31
    assert int(meta["Is_PSB"].sum()) == 12
    assert int((1 - meta["Is_PSB"]).sum()) == 19
    assert meta["CASA_Ratio_Pct"].notna().all()
    assert (meta["CASA_Ratio_Pct"].between(10, 80)).all()


def test_rbi_policy_data_integrity(study_bundle):
    rbi, *_ = study_bundle
    assert len(rbi) == 63
    assert not rbi["Date"].duplicated().any()
    assert rbi["Date"].is_monotonic_increasing
    assert (rbi["Repo_Rate_After"] > 0).all()
    assert set(rbi["Decision"].unique()) == {"Hike", "Cut", "Hold"}
    assert (rbi.loc[rbi["Repo_Change_bps"] > 0, "Decision"] == "Hike").all()
    assert (rbi.loc[rbi["Repo_Change_bps"] < 0, "Decision"] == "Cut").all()
    assert (rbi.loc[rbi["Repo_Change_bps"] == 0, "Decision"] == "Hold").all()
    # Verify latest official 4 Dec 2026 record
    latest = rbi.iloc[-1]
    assert latest["Date"] == pd.Timestamp("2026-12-04")
    assert float(latest["Repo_Rate_After"]) == 6.00
    assert float(latest["Repo_Change_bps"]) == 50.0


def test_estimation_window_exact_120_sessions(study_bundle):
    _, _, _, res = study_bundle
    assert (EST_END_OFFSET - EST_START_OFFSET + 1) == MIN_ESTIMATION_OBS == 120
    assert (res.car_df["Estimation_N"] == 120).all()
    # Zero internal NaNs in canonical Nifty 50 returns after day 0
    assert res.returns["Nifty 50"].iloc[1:].isna().sum() == 0
    # Zero duplicate trading dates
    assert not res.trading_calendar.duplicated().any()


def test_no_casa_lookahead_in_ols(study_bundle):
    _, _, _, res = study_bundle
    assert (res.ols_data["Event_Date"] >= CASA_COMMON_CUTOFF).all()
    assert int(res.ols_model.nobs) == len(res.ols_data)
    assert np.isclose(res.ols_model.rsquared, float(res.ols_hc1.rsquared), rtol=1e-9)
    # HC1 must produce identical point estimates to conventional OLS
    assert np.allclose(res.ols_model.params.to_numpy(), np.asarray(res.ols_hc1.params), rtol=1e-9)


def test_car_summation_matches_daily_abnormal_returns(study_bundle):
    _, _, _, res = study_bundle
    # Verify CAR[-1,+1] == sum of AR[-1], AR[0], AR[+1] on a sample of 25 bank-events
    sample = res.car_df.dropna(subset=["CAR_m11", "CAR_05"]).head(25)
    ar = res.abnormal_returns_df
    for _, row in sample.iterrows():
        sub = ar[(ar["Event_Date"] == row["Event_Date"]) & (ar["Bank"] == row["Bank"])]
        ar_m11 = sub[sub["Relative_Day"].isin([-1, 0, 1])]["AR"].sum()
        ar_05 = sub[sub["Relative_Day"].isin([0, 1, 2, 3, 4, 5])]["AR"].sum()
        assert np.isclose(row["CAR_m11"], ar_m11, atol=1e-10)
        assert np.isclose(row["CAR_05"], ar_05, atol=1e-10)


def test_m5_diagnostics_and_no_invented_data(study_bundle):
    _, _, _, res = study_bundle
    assert not res.vif_table.empty
    assert (res.vif_table["VIF"] >= 1.0).all()
    assert res.bank_availability_df["Bank"].nunique() == 31
    # Check post-2016 IPO banks have partial, never fabricated, coverage
    eq_row = res.bank_availability_df[res.bank_availability_df["Bank"] == "Equitas Small Finance Bank"].iloc[0]
    assert eq_row["First_Price_Date"] > "2020-01-01"
    assert eq_row["Events_With_CAR"] < 63


def test_m6_validation_and_human_signoff_gate(study_bundle):
    _, _, _, res = study_bundle
    fp = build_fact_pack(res)

    # Valid AI JSON passes
    good_ai = {
        "bullets": [
            "Latest policy window reflects a rate hike alongside observed abnormal returns.",
            "Regression results show statistical association rather than causation.",
            "Ownership and deposit coefficients remain statistically insignificant in this sample.",
        ],
        "numeric_claims": [
            {"metric_key": "latest_repo_change_bps", "value": fp["latest_repo_change_bps"]},
            {"metric_key": "latest_repo_rate_after_pct", "value": fp["latest_repo_rate_after_pct"]},
            {"metric_key": "primary_bank_event_rows", "value": fp["primary_bank_event_rows"]},
        ],
        "limitations": [
            "Fixed balance sheet snapshot limits time variation in cross sectional regressions.",
            "Actual rate changes differ from unexpected market policy surprises.",
            "Concurrent macro announcements can influence equity returns during event windows.",
        ],
        "human_review": "A designated reviewer must inspect and approve before circulation.",
    }
    res_good = validate_ai_response(good_ai, fp)
    assert res_good["status"] == "PASS"

    # Cannot be APPROVED without reviewer name
    assert evaluate_human_signoff(good_ai, res_good, "", "APPROVED")["status"] == "PENDING"
    # Cannot be APPROVED when validation FAILS
    bad_ai = dict(good_ai)
    bad_ai["numeric_claims"] = [{"metric_key": "latest_repo_change_bps", "value": 999}]
    res_bad = validate_ai_response(bad_ai, fp)
    assert res_bad["status"] == "FAIL"
    assert evaluate_human_signoff(bad_ai, res_bad, "Analyst", "APPROVED")["status"] == "BLOCKED"

    # Digits in prose fail
    digit_ai = dict(good_ai)
    digit_ai["bullets"] = ["Rate rose by 50 bps.", "Association is not causation.", "Results are insignificant."]
    assert validate_ai_response(digit_ai, fp)["status"] == "FAIL"

    # Valid PASS + reviewer + APPROVED succeeds
    assert evaluate_human_signoff(good_ai, res_good, "Lead Analyst", "APPROVED")["status"] == "APPROVED"


def test_graceful_missing_api_key_handling(study_bundle):
    _, _, _, res = study_bundle
    fp = build_fact_pack(res)
    from utils.ai_desk import generate_gemini_note
    import os
    old = os.environ.pop("GEMINI_API_KEY", None)
    try:
        out = generate_gemini_note(fp, api_key="")
        assert out["ai_json"] is None
        assert out["number_check"]["status"] == "PENDING"
        assert "GEMINI_API_KEY" in out["error"]
    finally:
        if old is not None:
            os.environ["GEMINI_API_KEY"] = old
