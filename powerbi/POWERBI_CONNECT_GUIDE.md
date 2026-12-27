# Power BI Desktop Star-Schema Connection Guide

This folder contains 3 clean, pre-modelled star-schema CSV tables generated directly from the audited M1–M5 Python pipeline so you can build or publish a Power BI report in under 5 minutes.

## Tables
- **`dim_banks.csv`** (31 rows) — Bank dimension (`Bank`, `Ticker`, `Sector`, `Sub_Category`, `CASA_Ratio_Pct`, `Source_Type`, `Audit_Status`, `First_Price_Date`, `Events_With_CAR`)
- **`dim_rbi_events.csv`** (63 rows) — Event dimension (`Event_Date`, `Decision`, `Repo_Change_bps`, `Repo_Rate_After`, `SDF_Rate`, `MSF_Rate`, `Policy_Stance`)
- **`fact_bank_event_cars.csv`** (1,901 rows) — Event-study fact table (`Event_Date`, `Bank`, `CAR_m11_pct`, `CAR_05_pct`, `Beta_Market_Model`, `Alpha_Market_Model`, `Est_R2`, `Estimation_N`)

## Relationships in Power BI Model View
1. `dim_banks[Bank]` (1) ──── (*) `fact_bank_event_cars[Bank]`
2. `dim_rbi_events[Event_Date]` (1) ──── (*) `fact_bank_event_cars[Event_Date]`

## Embedding Back Inside Streamlit (Optional)
After publishing the `.pbix` report to Power BI Service (*File → Publish → Embed report / Publish to web*), copy the embed URL into Streamlit Secrets:

```toml
POWERBI_EMBED_URL = "https://app.powerbi.com/view?r=YOUR_EMBED_TOKEN"
```

The Streamlit **Power BI & Data** tab automatically embeds the live Power BI canvas when `POWERBI_EMBED_URL` is configured.
