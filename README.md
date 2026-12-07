# Profitability Decision Support (Streamlit)

An interactive web app that helps management understand **why strong sales are not turning into profit**,
**where to intervene**, and **which actions could reach a profit or margin target**.

Users upload an order-level CSV (any file name). Every KPI, chart and insight is computed from that upload;
nothing about particular cities, products, campaigns, dates or row counts is hard-coded.

> **Privacy:** this is a public classroom app. Do not upload confidential or personal data. Uploads are processed
> in server memory for the current browser session only. They are never written to disk, cached across sessions,
> logged or sent to external services, and they are cleared when the file is removed or replaced.

## Features

| Tab | What it does |
|---|---|
| 📈 Overview | KPIs (sales, contribution profit, margin, return rate, rating, on-time delivery, discount), a profit bridge from list-price sales to profit, a ranking of which dimensions drive margin differences, and trends |
| 🔍 Profit drivers | Profit and cost structure by campaign, category, product, channel, city, discount band, delivery delay, units, time of day and distance; discount, delivery and returns analysis; a two-way heatmap |
| 💡 Management Insights | Plain-language findings generated from the current selection |
| 🧪 What-if scenarios | Levers: discount cap, campaign discount cut, return prevention (by reason), late-delivery fixes, product and delivery cost reduction, and cost recovery on returns. Shows actual vs scenario, a contribution bridge with an interaction term, and up to 6 saved scenarios to compare |
| 🎯 Goal seek | A target profit or margin, plus the levers and limits management accepts, produces a lean feasible plan, single-lever answers, or a proven/unproven "unattainable" verdict |
| ✅ Action priorities | Interventions ranked by estimated uplift ÷ effort, with evidence from the data and confidence notes; weakest segment combinations |
| 📘 Definitions & data quality | Metric formulas, reconciliation checks, data-cleaning log and assumptions |

Sidebar filters (date, campaign, category, product, channel, city, discount range) apply to every tab.

## Data format

Required columns (names are matched ignoring case, spaces and punctuation):
`Units, Gross_Sales_INR, Net_Sales_INR, Unit_Cost_INR, Delivery_Cost_INR, Returned`.

Optional columns unlock more analysis: `Order_ID, Order_Date, Order_Hour, City, Category, Product, Sales_Channel,
Campaign, List_Price_INR, Discount_Pct, Return_Handling_Cost_INR, Delivery_Distance_km, Promised_Delivery_Hours,
Actual_Delivery_Hours, Return_Reason, Customer_Rating, Contribution_Profit_INR`.

## Financial definitions

```
Gross sales           = Σ Gross_Sales (units × list price)
− Discounts           = Gross sales − Net sales
= Net sales           = Σ Net_Sales (after discount, before returns)
− Returned sales      = Net sales of returned orders (refunded)
= Revenue kept
− Product cost        = Σ Units × Unit_Cost (all orders; returned goods are not recovered)
− Delivery cost       = Σ Delivery_Cost (all orders)
− Return handling     = Σ Return_Handling_Cost
= Contribution profit
Profit margin         = Contribution profit ÷ Net sales
```

Each line is counted once. When the file has its own `Contribution_Profit_INR`, the app reconciles against it.
On the course dataset it matches 100% of rows.

## Scenario model (summary)

Each historical order is recalculated with all levers applied at once, which avoids double counting:
- **New discount:** `min(discount, cap) − cut`, never below 0.
- **Lost orders:** a user-set share of affected orders is lost per percentage point of discount removed. This is a demand assumption, not an estimate.
- **Prevented returns:** recover the net sale and the return-handling cost.
- **Late-delivery fixes:** prevent only returns whose reason mentions late/delay. No effect on ratings is assumed.

With no changes, the model reproduces actual results exactly. Results are expected values, not guarantees, and
historical associations are not treated as causal.

The goal seek uses the same model. A coordinate search finds the best plan within limits, then each lever is
scaled back and trimmed to the smallest change that meets the target. "Proven unattainable" means a rigorous
upper bound, computed by optimising each order separately, is below the target.

## Run locally

Requires Python **3.13** (tested with 3.13.17; 3.11–3.13 should work).

Windows (PowerShell):
```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

macOS / Linux:
```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open http://localhost:8501 and upload your CSV in the sidebar.

## Tests

The tests use synthetic data generated in memory. No dataset is needed.
```bash
.venv/Scripts/python.exe -m tests.test_analytics   # calculations, validation, goal seek, upper-bound proof
.venv/Scripts/python.exe -m tests.test_app         # end-to-end app tests with Streamlit AppTest
```

## Deploy (Streamlit Community Cloud)

1. Push this repository to GitHub. The dataset is excluded by `.gitignore`; users upload it in the app.
2. At https://share.streamlit.io choose **Create app → Deploy a public app from GitHub**.
3. Select the repository, branch `main`, and main file `app.py`.
4. Under **Advanced settings**, choose Python version **3.13**.
5. Deploy. No secrets, API keys or paid services are needed.

## Project structure

```
app.py               Streamlit user interface
analytics.py         Validation, cleaning, measures, insights, scenario model, goal seek
requirements.txt     Pinned dependencies
.streamlit/config.toml  Upload size limit, usage stats off, error details hidden
tests/               Synthetic-data generator and tests
```

## Limitations

- Scenario effects rest on stated assumptions, especially the demand response to discount changes, which
  cannot be estimated from this data. Pilot changes before scaling them up.
- The app analyses one table of orders. It has no customer-level, inventory or marketing-spend data, so
  customer lifetime value and campaign spend are not included.
- Uploads are limited to 50 MB.
