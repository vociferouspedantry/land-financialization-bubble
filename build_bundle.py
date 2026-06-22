"""
ISFO — Frontend Data Bundler
=============================
Compresses the panel, bubble model output, and district registry into a
single isfo_bundle.json consumed by the dashboard's vanilla-JS frontend.
Keeps payload small by rounding aggressively and dropping unused columns.

Run AFTER generate_data.py and train_bubble_model.py.
"""

import pandas as pd
import numpy as np
import json

panel = pd.read_csv("isfo_panel.csv")
bubble = pd.read_csv("bubble_predictions.csv")[["district", "year", "bubble_probability"]]
df = panel.merge(bubble, on=["district", "year"], how="left")
df["bubble_probability"] = df["bubble_probability"].fillna(0)

YEAR_MIN, YEAR_MAX = int(df.year.min()), int(df.year.max())

ARCHETYPE_LABELS = {
    "ncr_speculative": "NCR Speculative Corridor",
    "metro_coastal": "Coastal Metro",
    "it_services_metro": "IT/Services Metro",
    "industrial_diversified": "Industrial / Manufacturing Belt",
    "tier2_emerging": "Tier-2 Emerging Hub",
    "remittance_coastal": "Remittance-Linked Coastal",
    "agrarian_interior": "Agrarian Interior",
}

SERIES_FIELDS = [
    "gdp_cr", "gdp_growth_pct", "land_index", "land_growth_pct",
    "bank_credit_cr", "credit_growth_pct", "housing_loans_cr", "msme_loans_cr",
    "nbfc_penetration_pct", "equity_participation_pct", "mf_penetration_pct",
    "demat_accounts_lakh", "population_lakh", "LFR", "credit_to_land_multiplier",
    "capital_allocation_efficiency", "wealth_inflation_pct", "cpi_pct",
    "inflation_gap_pct", "wealth_effect_score", "rental_yield_pct",
    "housing_inventory_months", "construction_activity_index",
    "net_migration_rate_pct", "manufacturing_intensity", "circle_rate_gap",
    "bubble_probability", "nightlight_radiance",
]


def round_or_none(v, nd=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return round(float(v), nd)


districts_out = []
for name, g in df.groupby("district"):
    g = g.sort_values("year")
    first = g.iloc[0]
    series = {f: [round_or_none(v) for v in g[f].tolist()] for f in SERIES_FIELDS}
    districts_out.append(dict(
        district=name,
        state=first.state,
        lat=round(float(first.lat), 4),
        lon=round(float(first.lon), 4),
        archetype=first.archetype,
        archetype_label=ARCHETYPE_LABELS.get(first.archetype, first.archetype),
        years=g["year"].tolist(),
        series=series,
    ))

# National aggregates per year (population-weighted where sensible)
national = []
for year, g in df.groupby("year"):
    w = g["population_lakh"]
    national.append(dict(
        year=int(year),
        avg_LFR=round_or_none((g["LFR"] * w).sum() / w.sum()),
        avg_capital_allocation_efficiency=round_or_none((g["capital_allocation_efficiency"] * w).sum() / w.sum()),
        avg_bubble_probability=round_or_none(g["bubble_probability"].mean()),
        total_gdp_cr=round_or_none(g["gdp_cr"].sum(), 0),
        total_bank_credit_cr=round_or_none(g["bank_credit_cr"].sum(), 0),
        avg_cpi_pct=round_or_none(g["cpi_pct"].mean()),
        avg_wealth_inflation_pct=round_or_none((g["wealth_inflation_pct"] * w).sum() / w.sum()),
        n_overheating=int((g["bubble_probability"] > 0.5).sum()),
    ))

# Bubble radar (latest year, top 20)
latest_year = df.year.max()
radar = (df[df.year == latest_year]
         .sort_values("bubble_probability", ascending=False)
         .head(20)[["district", "state", "bubble_probability", "LFR", "rental_yield_pct",
                     "housing_inventory_months", "archetype"]])
radar_out = [dict(
    district=r.district, state=r.state,
    bubble_probability=round_or_none(r.bubble_probability, 3),
    LFR=round_or_none(r.LFR), rental_yield_pct=round_or_none(r.rental_yield_pct),
    housing_inventory_months=round_or_none(r.housing_inventory_months, 1),
    archetype=r.archetype,
) for r in radar.itertuples()]

# Credit flow Sankey (latest year, national aggregate, modeled split)
latest = df[df.year == latest_year]
total_credit = latest["bank_credit_cr"].sum()
total_housing = latest["housing_loans_cr"].sum()
total_msme = latest["msme_loans_cr"].sum()
total_other = max(total_credit - total_housing - total_msme, 0)
# Split housing loans into "real demand" vs "speculative absorption" using LFR-weighted split
spec_share = float((latest["LFR"].clip(0, 4) / 4 * latest["housing_loans_cr"]).sum() / total_housing)
sankey = dict(
    total_credit_cr=round_or_none(total_credit, 0),
    flows=[
        dict(source="Bank Credit", target="Real Estate / Land", value=round_or_none(total_housing, 0)),
        dict(source="Bank Credit", target="MSME / Manufacturing", value=round_or_none(total_msme, 0)),
        dict(source="Bank Credit", target="Other (Services/Consumption)", value=round_or_none(total_other, 0)),
        dict(source="Real Estate / Land", target="Speculative Absorption", value=round_or_none(total_housing * spec_share, 0)),
        dict(source="Real Estate / Land", target="Genuine Housing Demand", value=round_or_none(total_housing * (1 - spec_share), 0)),
    ]
)

with open("model_metrics.json") as f:
    model_metrics = json.load(f)

bundle = dict(
    meta=dict(
        title="India Spatial Financialization Observatory",
        year_min=YEAR_MIN, year_max=YEAR_MAX, latest_year=int(latest_year),
        n_districts=len(districts_out),
        generated_note="Synthetic data calibrated to documented stylised facts; methodology demo, not published statistics.",
    ),
    districts=districts_out,
    national=national,
    bubble_radar=radar_out,
    sankey=sankey,
    model_metrics=model_metrics,
    archetype_labels=ARCHETYPE_LABELS,
)

with open("isfo_bundle.json", "w") as f:
    json.dump(bundle, f, separators=(",", ":"))

import os
size_kb = os.path.getsize("isfo_bundle.json") / 1024
print(f"Bundle written: {size_kb:.0f} KB, {len(districts_out)} districts, years {YEAR_MIN}-{YEAR_MAX}")
