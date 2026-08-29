"""Business Data Loader for Causal Decision Agent.

Generates and loads realistic, flat-table business datasets into the DuckDB
database. These datasets cover the most common analysis patterns companies face:

  1. ad_spend_sales        -- Daily advertising spend vs. revenue (time-series / DML causal)
  2. email_campaign        -- Email open/click A/B test (randomized experiment)
  3. subscription_churn    -- Subscription churn drivers (observational / DML)
  4. pricing_panel         -- Regional price change impact (panel / DiD)
  5. product_funnel        -- Weekly product funnel metrics (time-series trend)

Run this script to rebuild the database with realistic data:
    .venv\Scripts\python load_business_data.py

Then test end-to-end via Claude using the MCP tools:
    profile_data(table_name="ad_spend_sales")
    analyze_question("Does increasing ad spend cause more revenue?", table_name="ad_spend_sales")
    analyze_question("Did the price change hurt retention?", table_name="pricing_panel")
"""

import os
import numpy as np
import pandas as pd
from datetime import date, timedelta

from causal_agent.data.duckdb_source import DuckDBSource

DB_FILE = "causal_decision_agent.db"
RNG = np.random.default_rng(seed=2024)


# ---------------------------------------------------------------------------
# 1. AD SPEND vs. REVENUE -- Time-series / Observational causal
#    Use case: "Does increasing our Google Ads spend drive more revenue?"
#    Treatment: ad_spend_usd  |  Outcome: revenue_usd
#    Confounders: day_of_week, is_holiday, organic_sessions
# ---------------------------------------------------------------------------
def generate_ad_spend_sales(n_days: int = 730) -> pd.DataFrame:
    """730 days of daily ad spend & revenue data for a mid-size e-commerce brand."""
    start = date(2023, 1, 1)
    dates = [start + timedelta(days=i) for i in range(n_days)]

    day_of_week = np.array([d.weekday() for d in dates])
    is_weekend = (day_of_week >= 5).astype(int)
    day_idx = np.arange(n_days)
    seasonal = 1.0 + 0.3 * np.sin(2 * np.pi * day_idx / 365 - np.pi / 2)
    organic_sessions = (RNG.poisson(lam=seasonal * 4000, size=n_days)).astype(float)

    holiday_days = {date(2023, 1, 1), date(2023, 7, 4), date(2023, 11, 23),
                    date(2023, 12, 25), date(2024, 1, 1), date(2024, 7, 4),
                    date(2024, 11, 28), date(2024, 12, 25)}
    is_holiday = np.array([1 if d in holiday_days else 0 for d in dates])

    base_spend = 3000 + 1500 * is_weekend + 800 * seasonal
    ad_spend = np.clip(base_spend + RNG.normal(0, 400, n_days), 500, 12000)

    true_causal_effect = 1.8
    revenue = (
        15000
        + true_causal_effect * ad_spend
        + 1.2 * organic_sessions
        + 8000 * is_holiday
        + 5000 * is_weekend
        + RNG.normal(0, 1200, n_days)
    )
    revenue = np.clip(revenue, 0, None)

    return pd.DataFrame({
        "date": [d.isoformat() for d in dates],
        "ad_spend_usd": np.round(ad_spend, 2),
        "revenue_usd": np.round(revenue, 2),
        "organic_sessions": organic_sessions.astype(int),
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "day_of_week": day_of_week,
        "channel": RNG.choice(["google", "facebook", "tiktok"], size=n_days, p=[0.5, 0.35, 0.15]),
    })


# ---------------------------------------------------------------------------
# 2. EMAIL CAMPAIGN A/B TEST -- Randomized experiment
#    Use case: "Did our new personalised subject line increase conversions?"
#    Treatment: is_treated  |  Outcome: purchased
# ---------------------------------------------------------------------------
def generate_email_campaign(n_customers: int = 20_000) -> pd.DataFrame:
    """20k customer randomized A/B test on personalised email subject lines."""
    customer_id = np.arange(1, n_customers + 1)

    customer_segment = RNG.choice(["bronze", "silver", "gold"], size=n_customers, p=[0.55, 0.30, 0.15])
    days_since_last_purchase = RNG.exponential(scale=45, size=n_customers).clip(1, 365).astype(int)
    account_age_days = RNG.integers(30, 1825, size=n_customers)

    is_treated = RNG.integers(0, 2, size=n_customers)

    base_prob = {"bronze": 0.04, "silver": 0.09, "gold": 0.18}
    p_buy_ctrl = np.array([base_prob[s] for s in customer_segment])
    p_buy_ctrl *= np.exp(-days_since_last_purchase / 180)

    treatment_lift = 0.025
    p_buy_treat = np.clip(p_buy_ctrl + treatment_lift * is_treated, 0, 1)
    purchased = RNG.binomial(1, p_buy_treat).astype(int)

    rev_base = {"bronze": 35, "silver": 75, "gold": 180}
    revenue_if_purchased = np.where(
        purchased == 1,
        np.round([RNG.exponential(rev_base[s]) for s in customer_segment], 2),
        0.0
    )

    email_open_prob = np.where(is_treated == 1, 0.38, 0.26)

    return pd.DataFrame({
        "customer_id": customer_id,
        "is_treated": is_treated,
        "customer_segment": customer_segment,
        "days_since_last_purchase": days_since_last_purchase,
        "account_age_days": account_age_days,
        "email_opened": RNG.binomial(1, email_open_prob).astype(int),
        "purchased": purchased,
        "revenue_if_purchased": revenue_if_purchased,
    })


# ---------------------------------------------------------------------------
# 3. SUBSCRIPTION CHURN DRIVERS -- Observational / DML
#    Use case: "Does a price increase cause customers to churn?"
#    Treatment: received_price_increase (non-random)
#    Outcome: churned_within_90d
#    Confounders: plan_tier, tenure_months, support_tickets, nps_score
# ---------------------------------------------------------------------------
def generate_subscription_churn(n_customers: int = 15_000) -> pd.DataFrame:
    """15k SaaS subscription customers with observational price-increase treatment."""
    customer_id = np.arange(1, n_customers + 1)

    plan_tier = RNG.choice(["starter", "growth", "enterprise"], size=n_customers, p=[0.50, 0.35, 0.15])
    tenure_months = RNG.integers(1, 60, size=n_customers)
    monthly_arr = {"starter": 49, "growth": 199, "enterprise": 899}
    arr = np.array([monthly_arr[p] * 12 for p in plan_tier], dtype=float)
    support_tickets = np.array([RNG.poisson({"starter": 0.5, "growth": 1.2, "enterprise": 2.0}[p]) for p in plan_tier])
    nps_score = np.clip(np.array([RNG.normal({"starter": 5.8, "growth": 7.0, "enterprise": 7.8}[p], 1.8) for p in plan_tier]), 0, 10)

    p_treated = np.array([{"starter": 0.05, "growth": 0.45, "enterprise": 0.70}[p] for p in plan_tier])
    received_price_increase = RNG.binomial(1, p_treated).astype(int)

    true_price_effect = 0.08
    logit = (
        -2.5
        + true_price_effect * received_price_increase
        - 0.02 * tenure_months
        + 0.15 * support_tickets
        - 0.18 * nps_score
        + RNG.normal(0, 0.3, n_customers)
    )
    p_churn = 1 / (1 + np.exp(-logit))
    churned_within_90d = RNG.binomial(1, p_churn).astype(int)

    return pd.DataFrame({
        "customer_id": customer_id,
        "plan_tier": plan_tier,
        "tenure_months": tenure_months,
        "arr_usd": arr.astype(int),
        "support_tickets_last_90d": support_tickets,
        "nps_score": np.round(nps_score, 1),
        "received_price_increase": received_price_increase,
        "churned_within_90d": churned_within_90d,
    })


# ---------------------------------------------------------------------------
# 4. PRICING PANEL (DiD) -- Regional price change impact
#    Use case: "Did raising prices in the West region hurt order volume?"
#    Treatment: is_treated (west=1), Post: week >= 13
#    Outcome: weekly_orders  |  Unit: store_id
# ---------------------------------------------------------------------------
def generate_pricing_panel(n_stores: int = 80, n_weeks: int = 26) -> pd.DataFrame:
    """Panel of 80 stores over 26 weeks -- West region got a 15% price hike at week 13."""
    records = []
    intervention_week = 13

    for store_id in range(1, n_stores + 1):
        region = "west" if store_id <= n_stores // 2 else "east"
        is_treated_region = 1 if region == "west" else 0
        store_baseline = float(RNG.normal(200, 30))

        for week in range(1, n_weeks + 1):
            is_post = 1 if week >= intervention_week else 0
            trend = 0.5 * week
            true_did_effect = -25.0 * is_treated_region * is_post
            noise = float(RNG.normal(0, 12))
            daily_orders = max(0, store_baseline + trend + true_did_effect + noise)

            avg_order_value = float(RNG.normal(85 if (is_treated_region and is_post) else 72, 8))
            refund_rate = float(RNG.normal(3.2 if (is_treated_region and is_post) else 2.8, 0.5))

            records.append({
                "store_id": f"store_{store_id:03d}",
                "region": region,
                "is_treated": is_treated_region,
                "week": week,
                "is_post": is_post,
                "week_start_date": (date(2024, 1, 1) + timedelta(weeks=week - 1)).isoformat(),
                "weekly_orders": round(daily_orders),
                "avg_order_value_usd": round(avg_order_value, 2),
                "refund_rate_pct": round(max(0.0, refund_rate), 2),
            })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 5. PRODUCT FUNNEL METRICS -- Weekly time-series
#    Use case: "Is our funnel conversion rate trending up or down?"
# ---------------------------------------------------------------------------
def generate_product_funnel(n_weeks: int = 104) -> pd.DataFrame:
    """104 weeks (~2 years) of weekly product funnel metrics for a B2C app."""
    start = date(2023, 1, 2)
    records = []

    for w in range(n_weeks):
        week_date = start + timedelta(weeks=w)
        t = w / n_weeks
        trend_visits = 50_000 + 30_000 * t
        incident_penalty = -8000 if 40 <= w <= 50 else 0
        visits = max(0, int(RNG.normal(trend_visits + incident_penalty, 2000)))

        signup_rate = float(np.clip(RNG.normal(0.22 + 0.04 * t, 0.01), 0.10, 0.40))
        activation_rate = float(np.clip(RNG.normal(0.55 + 0.06 * t, 0.015), 0.30, 0.75))
        paid_conversion_rate = float(np.clip(RNG.normal(0.08 + 0.03 * t, 0.008), 0.02, 0.20))

        signups = int(visits * signup_rate)
        activations = int(signups * activation_rate)
        paid_conversions = int(signups * paid_conversion_rate)

        records.append({
            "week_start_date": week_date.isoformat(),
            "week_number": w + 1,
            "visits": visits,
            "signups": signups,
            "activations": activations,
            "paid_conversions": paid_conversions,
            "signup_rate_pct": round(signup_rate * 100, 2),
            "activation_rate_pct": round(activation_rate * 100, 2),
            "paid_conversion_rate_pct": round(paid_conversion_rate * 100, 2),
            "revenue_usd": round(paid_conversions * float(RNG.normal(42, 5)), 2),
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------
DATASETS = {
    "ad_spend_sales": {
        "fn": generate_ad_spend_sales,
        "description": "Daily ad spend vs. revenue (730 days). Observational causal / DML.",
        "suggested_question": "Does increasing ad spend cause more revenue?",
        "treatment": "ad_spend_usd",
        "outcome": "revenue_usd",
    },
    "email_campaign": {
        "fn": generate_email_campaign,
        "description": "Email A/B test, 20k customers, personalised subject line. Randomized experiment.",
        "suggested_question": "Did the personalized email campaign increase purchase rate?",
        "treatment": "is_treated",
        "outcome": "purchased",
    },
    "subscription_churn": {
        "fn": generate_subscription_churn,
        "description": "SaaS churn, 15k customers, price increase confounded by plan tier. Observational DML.",
        "suggested_question": "Does a price increase cause customers to churn?",
        "treatment": "received_price_increase",
        "outcome": "churned_within_90d",
    },
    "pricing_panel": {
        "fn": generate_pricing_panel,
        "description": "Panel of 80 stores x 26 weeks, West region price hike at week 13. Panel DiD.",
        "suggested_question": "Did the regional price increase reduce weekly orders?",
        "treatment": "is_treated",
        "outcome": "weekly_orders",
    },
    "product_funnel": {
        "fn": generate_product_funnel,
        "description": "104-week product funnel time-series. Trend detection.",
        "suggested_question": "Is our paid conversion rate trending up over time?",
        "treatment": None,
        "outcome": "paid_conversion_rate_pct",
    },
}


def main():
    if os.path.exists(DB_FILE):
        os.remove(DB_FILE)
        print(f"Removed old '{DB_FILE}'")

    print(f"Connecting to '{DB_FILE}'...")
    db = DuckDBSource(DB_FILE)

    print("\nGenerating and loading business datasets:\n")
    print(f"  {'Table':<25} {'Rows':>8}  Description")
    print("  " + "-" * 90)

    for table_name, meta in DATASETS.items():
        df = meta["fn"]()
        db.conn.register("_tmp", df)
        db.conn.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM _tmp')
        db.conn.unregister("_tmp")
        print(f"  {table_name:<25} {len(df):>8,}  {meta['description']}")

    db.conn.commit()
    db.close()

    print("\nDatabase loaded successfully!\n")
    print("=" * 70)
    print("TEST THESE WITH CLAUDE via MCP tools:\n")
    for table_name, meta in DATASETS.items():
        print(f"  Table: {table_name}")
        print(f'    profile_data(table_name="{table_name}")')
        print(f'    analyze_question("{meta["suggested_question"]}", table_name="{table_name}")')
        if meta["treatment"]:
            print(f'    estimate_causal_effect(treatment="{meta["treatment"]}", outcome="{meta["outcome"]}", table_name="{table_name}")')
        print()
    print("=" * 70)


if __name__ == "__main__":
    main()
