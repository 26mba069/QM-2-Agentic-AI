"""Generate synthetic, internally consistent order data in memory for tests.

Labels (cities, products, campaigns) are deliberately different from any real
dataset so tests can prove that results are computed, not hard-coded.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

COLUMNS = ["Order_ID", "Order_Date", "Order_Hour", "City", "Category", "Product", "Sales_Channel", "Campaign",
           "Units", "List_Price_INR", "Discount_Pct", "Gross_Sales_INR", "Net_Sales_INR", "Unit_Cost_INR",
           "Delivery_Cost_INR", "Return_Handling_Cost_INR", "Delivery_Distance_km", "Promised_Delivery_Hours",
           "Actual_Delivery_Hours", "Returned", "Return_Reason", "Customer_Rating", "Contribution_Profit_INR"]


def make_orders(n: int = 2000, seed: int = 7, loss_campaign: str = "Clearance Blitz") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cities = ["Alpha City", "Beta Town", "Gamma Port"]
    catalog = {"Gadgets": ["Widget", "Gizmo"], "Garden": ["Hose", "Rake"], "Toys": ["Kite", "Puzzle"]}
    campaigns = ["Evergreen", "Spring Promo", loss_campaign]
    cat = rng.choice(list(catalog), n)
    prod = np.array([rng.choice(catalog[c]) for c in cat])
    camp = rng.choice(campaigns, n, p=[0.5, 0.3, 0.2])
    units = rng.choice([1, 2, 3], n, p=[0.7, 0.2, 0.1])
    price = rng.integers(500, 3000, n)
    disc = np.where(camp == "Evergreen", rng.uniform(0, 10, n),
                    np.where(camp == "Spring Promo", rng.uniform(10, 25, n), rng.uniform(40, 50, n))).round(1)
    gross = units * price
    net = (gross * (1 - disc / 100)).round(2)
    unit_cost = (price * rng.uniform(0.45, 0.6, n)).round(2)
    deliv = rng.uniform(40, 120, n).round(2)
    promised = rng.choice([24, 48], n)
    actual = (promised + rng.normal(np.where(camp == loss_campaign, 8, -2), 5, n)).clip(4).round(1)
    p_ret = np.where(camp == loss_campaign, 0.3, 0.08) + np.where(actual > promised, 0.05, 0)
    ret = rng.random(n) < p_ret
    reasons = np.where(ret, rng.choice(["Damaged", "Arrived Late", "Wrong Size"], n), None)
    rh = np.where(ret, rng.uniform(50, 150, n), 0).round(2)
    rating = np.where(rng.random(n) < 0.8, (4.5 - (actual > promised) * 1.0 - rng.uniform(0, 1, n)).clip(1, 5)
                      .round(1), np.nan)
    profit = (np.where(ret, 0, net) - units * unit_cost - deliv - rh).round(2)
    dates = pd.Timestamp("2024-03-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D")
    return pd.DataFrame({
        "Order_ID": [f"T{i:06d}" for i in range(n)], "Order_Date": dates.strftime("%Y-%m-%d"),
        "Order_Hour": rng.integers(0, 24, n), "City": rng.choice(cities, n), "Category": cat, "Product": prod,
        "Sales_Channel": rng.choice(["Kiosk", "Phone"], n), "Campaign": camp, "Units": units,
        "List_Price_INR": price, "Discount_Pct": disc, "Gross_Sales_INR": gross, "Net_Sales_INR": net,
        "Unit_Cost_INR": unit_cost, "Delivery_Cost_INR": deliv, "Return_Handling_Cost_INR": rh,
        "Delivery_Distance_km": rng.uniform(1, 15, n).round(1), "Promised_Delivery_Hours": promised,
        "Actual_Delivery_Hours": actual, "Returned": np.where(ret, "Yes", "No"), "Return_Reason": reasons,
        "Customer_Rating": rating, "Contribution_Profit_INR": profit})[COLUMNS]


def to_csv_bytes(df: pd.DataFrame, **kw) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False, **kw)
    return buf.getvalue().encode("utf-8")
