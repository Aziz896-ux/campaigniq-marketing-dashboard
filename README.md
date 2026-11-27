# CampaignIQ: Marketing Performance Dashboard

A Streamlit dashboard that helps a **Marketing Director** see where the ad budget works best and how many qualified leads to expect in the next 14 days.

Built as the final dashboard project of the *Deep Learning for Time Series* course (Master's in Business Analytics, Mediterranean School of Business, Tunis, November 2026).

![Executive Overview](screenshots/overview.png)

## The business question

CloudLedger, a B2B software company, runs ads on 4 channels (Paid Search, Social Media, Display, Email) with 3 campaign types (Awareness, Lead Gen, Retargeting), which gives 12 segments. The Marketing Director wants to know:

1. Where does the marketing funnel lose people?
2. Which channels and campaigns bring the cheapest qualified leads?
3. How many qualified leads will sales receive in the next 14 days?
4. Where should the next dollar of budget go?

## The data

| File | Content |
|---|---|
| `historical_data.csv` | 8,760 daily rows (Jan 2024 – Dec 2025) for the 12 segments: spend, impressions, clicks, leads, qualified leads, customers, revenue, campaign flights, data-quality flags |
| `predictions.csv` | 14-day forecasts of qualified leads: backtest on Q4 2025 (6 forecast origins) and the future 14 days |
| `model_info.json` | Model description and error metrics (MAE, RMSE, sMAPE) |

**Important:** the data are synthetic and the "LSTM" forecasts are simulated outputs provided by the course. No neural network was trained in this repository. The dashboard labels them as simulated.

## What the dashboard contains (8 pages)

| Page | What it shows |
|---|---|
| Executive Overview | 3 key takeaways, then KPI cards: spend, qualified leads, cost per qualified lead, customers, ROAS, conversion rate, each compared with the previous period |
| Funnel & Efficiency | Impressions → clicks → leads → qualified leads → customers, with the stage where each segment loses the most |
| Flights & Budget | Effect of Brand Awareness "flights" (short ad bursts) and spend changes on leads |
| Segment Comparison | The 12 segments compared on 9 metrics (cost per lead, share of spend vs share of leads…) |
| Lead Forecast | Actual leads vs the 14-day forecast, with an error band and an optional backtest view |
| Model Diagnostics | Forecast error by day, horizon and segment, and unusual days explained |
| Budget Planner | Scenario tool: which segment gets the most extra leads from +10% budget, and what a budget transfer would change |
| Data, Export & Method | CSV downloads, data-quality checks and the formulas used |

A filter bar at the top of every page sets the period, channel and campaign type.

![Lead Forecast](screenshots/forecast.png)

## Main findings

- **Email Retargeting** brings the cheapest qualified leads (about $1.79 each); **Display Awareness** is the most expensive (about $288).
- Brand Awareness takes about 40% of spend but brings only 5% of qualified leads. Its role is to feed the other campaigns, so it should be judged on that, not on its own cost per lead.
- The forecast expects about **9,100 qualified leads** in the next 14 days.
- **Limitation found:** the forecast only looks at the past, so it cannot see planned ad flights coming. In the first week of the November 2025 flight, its error on Awareness segments was about **1.9× higher** than on other days. A real model should get the flight calendar and planned spend as inputs.

![Budget Planner](screenshots/planner.png)

## How to run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at http://localhost:8501. Keep the CSV and JSON files in the same folder as `app.py`.

## Tools

Python · Streamlit · Plotly · pandas · NumPy
