# ISFO — India Spatial Financialization Observatory

A district-level macro-financial framework answering one question: **how much
of India's wealth creation is productive economic expansion versus
land-price and financial-asset inflation?**

## What's here

- **`isfo_dashboard.html`** — the full interactive dashboard. Open it directly
  in a browser; no server required, no external dependencies (data is inlined).
- **`data/generate_data.py`** — generates the 45-district × 22-year (2005–2026)
  panel, calibrated to documented stylised facts about Indian land/credit
  markets (NCR speculative belt, 2016 demonetisation shock, post-2024 metro
  re-acceleration, etc.)
- **`data/train_bubble_model.py`** — trains an XGBoost classifier estimating
  district-level land-bubble probability, using a transparent heuristic label
  built from four canonical pre-crisis signatures (credit/income divergence,
  rental-yield compression, inventory overhang, circle-rate gap).
- **`data/build_bundle.py`** — compresses panel + model output into the single
  JSON consumed by the dashboard frontend.
- **`data/isfo_panel.csv`**, **`bubble_predictions.csv`**, **`bubble_radar_top20.csv`**
  — raw outputs, useful if you want to pull this into a paper, a notebook, or
  re-aggregate differently.

## The framework

Three indices drive everything:

1. **Land Financialization Ratio (LFR)** = 3yr land appreciation CAGR ÷ 3yr
   GDP growth CAGR. Below 1 = income-led growth. Above 3 = speculative zone.
2. **Credit-to-Land Multiplier (CLM)** = ₹ of land value appreciation per ₹1
   of new bank credit. High values mean credit is chasing asset prices.
3. **Capital Allocation Efficiency (CAE)** = composite score estimating what
   share of new credit plausibly funds productive capacity vs. land absorption.

The dashboard surfaces these through a heat map with a 21-year time machine,
a bubble early-warning radar, a credit-flow Sankey, and a full per-district
explorer.

## On the data

**This is a methodology demonstration, not a published dataset.** District-level
land transaction and credit-deployment data in India is fragmented across
state registration departments with no unified API — so real numbers at this
granularity don't exist in one place to pull from. Rather than fabricate
numbers that look authoritative, every series here is synthetically generated
but *structurally calibrated* to known, citable patterns (the NCR land mania
of 2010–14, demonetisation's land-market shock, etc.), so the indices and
classifier are fully functional and ready to receive real feeds.

To make this a genuine research instrument, swap district-by-district into
`generate_data.py`'s output schema:

| Series | Real source |
|---|---|
| GDP, GVA | MOSPI district series |
| Land index | NHB RESIDEX + State Registration Dept. transactions |
| Bank credit, housing/MSME loans | RBI Basic Statistical Returns |
| NBFC penetration | RBI NBFC sector reports |
| Equity/demat participation | NSE / CDSL |
| Night-lights | VIIRS (NOAA) |
| Migration | Census / NSS migration rounds |

No downstream code (indices, classifier, dashboard) needs to change — only
the panel-construction step.

## Regenerating

```bash
cd data
python3 generate_data.py        # → isfo_panel.csv
python3 train_bubble_model.py   # → bubble_predictions.csv, model_metrics.json
python3 build_bundle.py         # → isfo_bundle.json (paste into dashboard <script id="isfo-data">)
```
