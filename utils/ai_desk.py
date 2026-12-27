"""M6 AI Treasury Desk utilities: Fact-pack construction, Gemini invocation, deterministic validation, and sign-off gate.

Strictly enforces:
  code computes numbers -> Gemini drafts note -> Python validates claims & prose -> Human approves.
Never marks status APPROVED unless both deterministic validation == PASS and explicit human approval are recorded.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd

NUMBER_WORD_PATTERN = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|"
    r"first|second|third|fourth|fifth|single|double|twice|half|quarter)\b",
    flags=re.IGNORECASE,
)

DEFAULT_MODELS = ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash"]


def build_fact_pack(results: Any) -> dict[str, Any]:
    """Construct validated fact pack strictly from computed StudyResults."""
    latest_event = results.rbi_events.sort_values("Date").iloc[-1]
    latest_dt = pd.Timestamp(latest_event["Date"])
    latest_rows = results.car_df.loc[results.car_df["Event_Date"] == latest_dt]
    latest_primary = latest_rows.dropna(subset=["CAR_m11"])
    latest_robust = latest_rows.dropna(subset=["CAR_05"])

    fact_pack: dict[str, Any] = {
        "data_cutoff": results.data_cutoff,
        "rbi_event_count_in_history": int(len(results.rbi_raw)),
        "active_bank_count": int(len(results.active_banks)),
        "primary_bank_event_rows": int(len(results.ols_data)),
        "primary_distinct_events": int(results.ols_data["Event_Date"].nunique()),
        "primary_ols_r_squared": float(results.ols_model.rsquared),
        "primary_ols_adjusted_r_squared": float(results.ols_model.rsquared_adj),
        "primary_repo_change_coefficient": float(results.ols_model.params["Repo_Change_bps"]),
        "primary_repo_change_p_hc1": float(np.asarray(results.ols_hc1.pvalues)[1]),
        "primary_psb_coefficient": float(results.ols_model.params["Is_PSB"]),
        "primary_psb_p_hc1": float(np.asarray(results.ols_hc1.pvalues)[2]),
        "primary_casa_coefficient": float(results.ols_model.params["CASA_Ratio_Pct"]),
        "primary_casa_p_hc1": float(np.asarray(results.ols_hc1.pvalues)[3]),
        "m5_robust_bank_event_rows": int(len(results.m5_data)),
        "m5_robust_distinct_events": int(results.m5_data["Event_Date"].nunique()),
        "latest_policy_date": latest_dt.date().isoformat(),
        "latest_policy_decision": str(latest_event["Decision"]),
        "latest_repo_change_bps": int(latest_event["Repo_Change_bps"]),
        "latest_repo_rate_after_pct": float(latest_event["Repo_Rate_After"]),
        "latest_event_primary_bank_count": int(len(latest_primary)),
        "latest_event_mean_CAR_m11_pct": float(latest_primary["CAR_m11"].mean() * 100) if not latest_primary.empty else None,
        "latest_event_mean_CAR_05_pct": float(latest_robust["CAR_05"].mean() * 100) if not latest_robust.empty else None,
    }
    for decision in ["Hike", "Cut", "Hold"]:
        row = results.car_ttest_table.loc[results.car_ttest_table["Decision"] == decision]
        if not row.empty:
            mean_val = row.iloc[0]["Mean_CAR_pct"]
            p_val = row.iloc[0]["p_value_two_sided"]
            fact_pack[f"mean_event_CAR_pct_{decision.lower()}"] = None if pd.isna(mean_val) else float(mean_val)
            fact_pack[f"mean_event_CAR_p_value_{decision.lower()}"] = None if pd.isna(p_val) else float(p_val)
        else:
            fact_pack[f"mean_event_CAR_pct_{decision.lower()}"] = None
            fact_pack[f"mean_event_CAR_p_value_{decision.lower()}"] = None
    return fact_pack


def build_treasury_prompt(fact_pack: dict[str, Any]) -> str:
    """Build strict JSON-schema prompt for Gemini without allowing invented numbers."""
    return f"""You are writing a short internal treasury-desk research note for an Indian bank.
Write the note primarily about the latest policy event where its event-window data are available, and place the cross-sectional regression context in the limitations. Use only the facts in the JSON below. Do not calculate, infer, or invent any new number.
Return strict JSON with exactly these keys:
  bullets: an array of exactly three short strings (plain-English interpretation; do not include digits or number words such as one, two, first or double)
  numeric_claims: an array of objects with exactly the keys metric_key and value; values must be copied exactly from the fact pack and metric_key must be a key in it
  limitations: an array of exactly three concise strings (do not include digits or number words)
  human_review: one concise string reminding that a human must approve before circulation (do not include digits or number words)
The note must distinguish statistical association from causation, describe insignificant results as insignificant, and must not call a bank a winner or loser unless the supplied estimates support only a cautious relative description. Do not provide investment advice.
FACT PACK JSON:
{json.dumps(fact_pack, indent=2)}"""


def parse_json_reply(raw_text: str) -> dict[str, Any]:
    """Parse a single JSON object allowing harmless markdown fences."""
    candidate = str(raw_text).strip()
    candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*```$", "", candidate)
    start = candidate.find("{")
    if start < 0:
        raise ValueError("Gemini response did not contain a JSON object.")
    try:
        parsed, _ = json.JSONDecoder().raw_decode(candidate[start:])
        return parsed
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", candidate[start:])
        parsed, _ = json.JSONDecoder().raw_decode(repaired)
        return parsed


def validate_ai_response(ai_json: dict[str, Any] | None, fact_pack: dict[str, Any]) -> dict[str, Any]:
    """Deterministic Python validation of schema, numeric claims, and prose hygiene."""
    if ai_json is None:
        return {
            "status": "PENDING",
            "valid_claims": 0,
            "invalid_claims": [],
            "schema_errors": [],
            "prose_digit_check": "PENDING",
            "prose_number_word_check": "PENDING",
            "schema_check": "PENDING",
        }

    required_keys = {"bullets", "numeric_claims", "limitations", "human_review"}
    schema_errors: list[str] = []
    if not isinstance(ai_json, dict):
        schema_errors.append("Top-level response must be a JSON object.")
    else:
        actual_keys = set(ai_json.keys())
        if actual_keys != required_keys:
            schema_errors.append(f"Expected exactly {sorted(required_keys)}; received {sorted(actual_keys)}.")

    bullets = ai_json.get("bullets", []) if isinstance(ai_json, dict) else []
    claims = ai_json.get("numeric_claims", []) if isinstance(ai_json, dict) else []
    limitations = ai_json.get("limitations", []) if isinstance(ai_json, dict) else []
    human_review = ai_json.get("human_review", None) if isinstance(ai_json, dict) else None

    if not isinstance(bullets, list) or len(bullets) != 3 or not all(isinstance(x, str) for x in bullets):
        schema_errors.append("bullets must contain exactly three strings.")
    if not isinstance(claims, list) or len(claims) == 0:
        schema_errors.append("numeric_claims must be a non-empty list.")
    if not isinstance(limitations, list) or len(limitations) != 3 or not all(isinstance(x, str) for x in limitations):
        schema_errors.append("limitations must contain exactly three strings.")
    if not isinstance(human_review, str) or not human_review.strip():
        schema_errors.append("human_review must be a non-empty string.")

    invalid: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    if isinstance(claims, list):
        for claim in claims:
            if not isinstance(claim, dict) or set(claim.keys()) != {"metric_key", "value"}:
                invalid.append({"claim": claim, "reason": "Each claim must contain exactly metric_key and value."})
                continue
            key = claim.get("metric_key")
            value = claim.get("value")
            if key in seen_keys:
                invalid.append({"claim": claim, "reason": "Duplicate metric_key."})
                continue
            seen_keys.add(key)
            if key not in fact_pack:
                invalid.append({"claim": claim, "reason": "Unknown metric_key."})
                continue
            expected = fact_pack[key]
            is_num = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
            if expected is None or not is_num or not np.isfinite(float(value)) or not np.isclose(
                float(value), float(expected), rtol=1e-5, atol=1e-6
            ):
                invalid.append({"claim": claim, "reason": f"Value does not match fact-pack value {expected}."})

    prose_parts = []
    if isinstance(bullets, list):
        prose_parts.extend(x for x in bullets if isinstance(x, str))
    if isinstance(limitations, list):
        prose_parts.extend(x for x in limitations if isinstance(x, str))
    if isinstance(human_review, str):
        prose_parts.append(human_review)
    prose_text = " ".join(prose_parts)

    prose_has_digits = bool(re.search(r"\d", prose_text))
    prose_has_number_words = bool(NUMBER_WORD_PATTERN.search(prose_text))
    schema_ok = len(schema_errors) == 0
    prose_ok = not prose_has_digits and not prose_has_number_words
    passed = schema_ok and prose_ok and len(invalid) == 0

    return {
        "status": "PASS" if passed else "FAIL",
        "valid_claims": (len(claims) - len(invalid)) if isinstance(claims, list) else 0,
        "invalid_claims": invalid,
        "schema_errors": schema_errors,
        "prose_digit_check": "PASS" if not prose_has_digits else "FAIL – digits found in prose fields",
        "prose_number_word_check": "PASS" if not prose_has_number_words else "FAIL – number words found in prose fields",
        "schema_check": "PASS" if schema_ok else "FAIL",
    }


def evaluate_human_signoff(
    ai_json: dict[str, Any] | None,
    number_check: dict[str, Any],
    reviewer: str,
    signoff_decision: str,
    notes: str = "",
) -> dict[str, str]:
    """Gate human sign-off strictly on available AI output and PASS deterministic check."""
    if ai_json is None:
        return {"status": "PENDING", "reason": "No Gemini response has been generated in this session."}
    if number_check.get("status") != "PASS":
        return {"status": "BLOCKED", "reason": "Resolve failed schema/number/prose checks before approval."}
    if reviewer.strip() and signoff_decision.strip().upper() == "APPROVED":
        return {
            "status": "APPROVED",
            "reviewer": reviewer.strip(),
            "notes": notes.strip() or "Verified structured claims against fact pack.",
            "reason": f"APPROVED by {reviewer.strip()}",
        }
    return {"status": "PENDING", "reason": "Awaiting explicit reviewer name and APPROVED selection."}


def generate_gemini_note(
    fact_pack: dict[str, Any],
    api_key: str | None = None,
    models: list[str] | None = None,
) -> dict[str, Any]:
    """Call Google Gemini via official google-genai SDK using env var or supplied secret."""
    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not resolved_key:
        return {
            "ai_json": None,
            "raw_reply": None,
            "model_used": None,
            "error": "GEMINI_API_KEY is not configured in environment variables or Streamlit secrets.",
            "number_check": validate_ai_response(None, fact_pack),
        }

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        return {
            "ai_json": None,
            "raw_reply": None,
            "model_used": None,
            "error": f"google-genai SDK not installed: {exc}",
            "number_check": validate_ai_response(None, fact_pack),
        }

    client = genai.Client(api_key=resolved_key)
    prompt = build_treasury_prompt(fact_pack)
    sys_msg = (
        "You are an assistant drafting an internal Indian bank treasury research note. "
        "Use only the supplied fact pack. Do not calculate, estimate, or invent numbers. "
        "Return exactly one valid JSON object matching the requested schema."
    )
    user_msg = (
        prompt
        + "\n\nJSON OUTPUT RULES: Return valid JSON with double quotes. "
        "Include exactly three bullets, five to eight numeric_claims copied directly from the fact pack "
        "without rounding, exactly three limitations, and one human_review string. "
        "Do not write any digits (0-9) or number words inside bullets, limitations, or human_review."
    )

    last_err = None
    for model_name in (models or DEFAULT_MODELS):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=user_msg,
                config=types.GenerateContentConfig(
                    system_instruction=sys_msg,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            raw_reply = (resp.text or "").strip()
            parsed = parse_json_reply(raw_reply)
            return {
                "ai_json": parsed,
                "raw_reply": raw_reply,
                "model_used": model_name,
                "error": None,
                "number_check": validate_ai_response(parsed, fact_pack),
            }
        except Exception as exc:
            last_err = exc
            continue

    return {
        "ai_json": None,
        "raw_reply": None,
        "model_used": None,
        "error": f"All Gemini models failed: {last_err}",
        "number_check": validate_ai_response(None, fact_pack),
    }
