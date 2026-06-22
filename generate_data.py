"""
ISFO — Data Generation Engine
==============================
Generates a calibrated district-level panel (2005-2026) for the India Spatial
Financialization Observatory.

IMPORTANT NOTE ON DATA PROVENANCE:
This module produces SYNTHETIC data, structurally calibrated to match publicly
known stylised facts about Indian land markets (e.g. NCR speculative excess,
industrial-belt income-led growth, coastal metro wealth effects). It is built
so that real data feeds (RBI sectoral credit, NHB RESIDEX, MOSPI district GVA,
VIIRS night-lights, Registration Dept. transactions) can be substituted
district-by-district without changing the downstream analytics, indices, or
dashboard code. Treat all output values as illustrative, not as published
statistics.

Run: python generate_data.py
Output: isfo_panel.csv, isfo_districts_geo.json
"""

import numpy as np
import pandas as pd
import json

np.random.seed(42)

# ---------------------------------------------------------------------------
# 1. DISTRICT REGISTRY
# ---------------------------------------------------------------------------
# Each district is tagged with an "archetype" that drives the calibration of
# every downstream series. Archetypes encode real, well-documented patterns
# in Indian spatial political economy (NCR speculation, SEZ-led industrial
# belts, coastal IT/finance metros, agrarian interiors, etc.)

DISTRICTS = [
    # name, state, lat, lon, archetype, base_gdp_2005 (₹ cr), population_2005 (lakh)
    ("Gurugram", "Haryana", 28.4595, 77.0266, "ncr_speculative", 8500, 8.7),
    ("Gautam Buddha Nagar (Noida)", "Uttar Pradesh", 28.5355, 77.3910, "ncr_speculative", 6200, 13.4),
    ("Faridabad", "Haryana", 28.4089, 77.3178, "ncr_speculative", 5400, 14.0),
    ("Ghaziabad", "Uttar Pradesh", 28.6692, 77.4538, "ncr_speculative", 4800, 24.0),
    ("South West Delhi", "Delhi", 28.5921, 76.9847, "ncr_speculative", 9200, 17.3),

    ("Pune", "Maharashtra", 18.5204, 73.8567, "industrial_diversified", 18500, 64.0),
    ("Thane", "Maharashtra", 19.2183, 72.9781, "metro_coastal", 22000, 89.0),
    ("Mumbai Suburban", "Maharashtra", 19.0760, 72.8777, "metro_coastal", 41000, 93.7),
    ("Mumbai City", "Maharashtra", 18.9388, 72.8354, "metro_coastal", 38000, 31.4),

    ("Bengaluru Urban", "Karnataka", 12.9716, 77.5946, "it_services_metro", 26500, 81.0),
    ("Hyderabad", "Telangana", 17.3850, 78.4867, "it_services_metro", 19800, 68.0),
    ("Rangareddy", "Telangana", 17.3000, 78.3000, "ncr_speculative", 5200, 24.5),
    ("Chennai", "Tamil Nadu", 13.0827, 80.2707, "metro_coastal", 21000, 71.0),
    ("Kancheepuram", "Tamil Nadu", 12.8342, 79.7036, "industrial_diversified", 6800, 23.0),

    ("Surat", "Gujarat", 21.1702, 72.8311, "industrial_diversified", 14200, 43.0),
    ("Ahmedabad", "Gujarat", 23.0225, 72.5714, "industrial_diversified", 17600, 60.0),
    ("Vadodara", "Gujarat", 22.3072, 73.1812, "industrial_diversified", 9800, 38.0),
    ("Rajkot", "Gujarat", 22.3039, 70.8022, "industrial_diversified", 7200, 36.0),

    ("Ludhiana", "Punjab", 30.9010, 75.8573, "industrial_diversified", 9100, 34.0),
    ("Jaipur", "Rajasthan", 26.9124, 75.7873, "tier2_emerging", 8400, 64.0),
    ("Indore", "Madhya Pradesh", 22.7196, 75.8577, "tier2_emerging", 7600, 38.0),
    ("Nagpur", "Maharashtra", 21.1458, 79.0882, "tier2_emerging", 6900, 41.0),
    ("Kochi (Ernakulam)", "Kerala", 9.9312, 76.2673, "remittance_coastal", 6100, 31.0),
    ("Thiruvananthapuram", "Kerala", 8.5241, 76.9366, "remittance_coastal", 5400, 33.0),

    ("Patna", "Bihar", 25.5941, 85.1376, "agrarian_interior", 3800, 47.0),
    ("Gaya", "Bihar", 24.7955, 84.9994, "agrarian_interior", 1400, 39.0),
    ("Muzaffarpur", "Bihar", 26.1209, 85.3647, "agrarian_interior", 1300, 41.0),
    ("Allahabad (Prayagraj)", "Uttar Pradesh", 25.4358, 81.8463, "agrarian_interior", 2600, 55.0),
    ("Gorakhpur", "Uttar Pradesh", 26.7606, 83.3732, "agrarian_interior", 2100, 38.0),
    ("Varanasi", "Uttar Pradesh", 25.3176, 82.9739, "agrarian_interior", 2800, 33.0),

    ("Bhubaneswar (Khordha)", "Odisha", 20.2961, 85.8245, "tier2_emerging", 4200, 19.0),
    ("Ranchi", "Jharkhand", 23.3441, 85.3096, "industrial_diversified", 4600, 29.0),
    ("Dhanbad", "Jharkhand", 23.7957, 86.4304, "industrial_diversified", 3900, 26.0),
    ("Visakhapatnam", "Andhra Pradesh", 17.6868, 83.2185, "industrial_diversified", 7800, 38.0),
    ("Coimbatore", "Tamil Nadu", 11.0168, 76.9558, "industrial_diversified", 8900, 34.0),
    ("Lucknow", "Uttar Pradesh", 26.8467, 80.9462, "tier2_emerging", 7400, 36.0),
    ("Kanpur Nagar", "Uttar Pradesh", 26.4499, 80.3319, "agrarian_interior", 4100, 45.0),
    ("Chandigarh", "Chandigarh", 30.7333, 76.7794, "metro_coastal", 6200, 9.0),
    ("Mohali", "Punjab", 30.7046, 76.7179, "ncr_speculative", 2400, 6.1),

    ("Guwahati (Kamrup)", "Assam", 26.1445, 91.7362, "tier2_emerging", 3100, 14.0),
    ("Dehradun", "Uttarakhand", 30.3165, 78.0322, "tier2_emerging", 2900, 14.5),
    ("Goa (North)", "Goa", 15.4909, 73.8278, "remittance_coastal", 3400, 8.2),
    ("Nashik", "Maharashtra", 19.9975, 73.7898, "industrial_diversified", 6300, 49.0),
    ("Jodhpur", "Rajasthan", 26.2389, 73.0243, "agrarian_interior", 2900, 31.0),
    ("Amritsar", "Punjab", 31.6340, 74.8723, "agrarian_interior", 3300, 23.0),
]

ARCHETYPES = {
    # growth: real GDP CAGR drift; land: land appreciation CAGR drift; vol: noise
    "ncr_speculative":        dict(gdp_cagr=0.082, land_cagr=0.165, credit_cagr=0.145, equity_part=0.085, vol=1.3),
    "metro_coastal":          dict(gdp_cagr=0.095, land_cagr=0.118, credit_cagr=0.125, equity_part=0.140, vol=1.0),
    "it_services_metro":      dict(gdp_cagr=0.118, land_cagr=0.128, credit_cagr=0.135, equity_part=0.165, vol=1.05),
    "industrial_diversified": dict(gdp_cagr=0.092, land_cagr=0.078, credit_cagr=0.098, equity_part=0.075, vol=0.85),
    "tier2_emerging":         dict(gdp_cagr=0.088, land_cagr=0.095, credit_cagr=0.108, equity_part=0.060, vol=1.1),
    "remittance_coastal":     dict(gdp_cagr=0.068, land_cagr=0.088, credit_cagr=0.082, equity_part=0.055, vol=0.95),
    "agrarian_interior":      dict(gdp_cagr=0.058, land_cagr=0.052, credit_cagr=0.065, equity_part=0.022, vol=0.9),
}

YEARS = list(range(2005, 2027))  # 2005-2026

# Macro shock calendar (affects all districts, archetype-weighted)
# 2008-09 GFC, 2013 taper tantrum, 2016 demonetisation, 2020-21 COVID, 2022 rate hikes
MACRO_SHOCKS = {
    2008: dict(gdp=-0.55, land=-0.35, credit=-0.40),
    2009: dict(gdp=-0.15, land=-0.10, credit=-0.20),
    2013: dict(gdp=-0.10, land=-0.05, credit=-0.08),
    2016: dict(gdp=-0.08, land=-0.22, credit=-0.18),   # demonetisation hit land hardest
    2017: dict(gdp=-0.05, land=-0.12, credit=-0.05),   # RERA + GST adjustment lag
    2020: dict(gdp=-0.62, land=-0.18, credit=-0.12),
    2021: dict(gdp=0.35, land=0.08, credit=0.10),      # post-covid asset reflation
    2022: dict(gdp=0.05, land=0.02, credit=-0.10),     # rate hike cycle
    2024: dict(gdp=0.08, land=0.15, credit=0.12),      # post-2024 NCR/metro re-acceleration
}


def simulate_district(name, state, lat, lon, archetype, base_gdp, base_pop):
    params = ARCHETYPES[archetype]
    rng = np.random.default_rng(abs(hash(name)) % (2**32))

    rows = []
    gdp = base_gdp
    land_index = 100.0
    credit = base_gdp * 0.6  # initial credit stock proxy
    pop = base_pop
    demat = base_pop * 0.015  # lakh demat accounts
    nightlight = 30 + 20 * rng.random()

    # Idiosyncratic district "speculative episode" — some districts get a multi-year
    # land mania independent of macro shocks (e.g. NCR 2010-14, Bengaluru periphery 2021-24)
    mania_start = None
    if archetype in ("ncr_speculative", "it_services_metro") and rng.random() < 0.7:
        mania_start = int(rng.integers(2009, 2021))
        mania_len = int(rng.integers(3, 6))

    for year in YEARS:
        shock = MACRO_SHOCKS.get(year, dict(gdp=0, land=0, credit=0))

        gdp_growth = params["gdp_cagr"] + shock["gdp"] * 0.3 + rng.normal(0, 0.018 * params["vol"])
        land_growth = params["land_cagr"] + shock["land"] * 0.5 + rng.normal(0, 0.035 * params["vol"])
        credit_growth = params["credit_cagr"] + shock["credit"] * 0.4 + rng.normal(0, 0.025 * params["vol"])

        if mania_start and mania_start <= year < mania_start + mania_len:
            intensity = 1.0 - abs(year - (mania_start + mania_len / 2)) / (mania_len / 2 + 0.01)
            land_growth += 0.14 * max(intensity, 0)
            credit_growth += 0.07 * max(intensity, 0)

        gdp *= (1 + gdp_growth)
        land_index *= (1 + land_growth)
        credit *= (1 + credit_growth)
        pop *= (1 + 0.014 + (0.022 if archetype in ("ncr_speculative", "it_services_metro", "metro_coastal") else 0.006) + rng.normal(0, 0.004))
        demat *= (1 + (0.28 if year >= 2016 else 0.12) + rng.normal(0, 0.03))  # demat boom post-2016
        nightlight *= (1 + gdp_growth * 0.6 + rng.normal(0, 0.02))

        gst = gdp * (0.062 + 0.01 * rng.random()) if year >= 2017 else np.nan
        housing_loans = credit * (0.32 + 0.08 * params["equity_part"] + rng.normal(0, 0.02))
        msme_loans = credit * (0.22 + rng.normal(0, 0.015))
        nbfc_penetration = min(0.45, 0.08 + 0.012 * (year - 2005) * (1.4 if archetype == "ncr_speculative" else 1.0) + rng.normal(0, 0.01))
        equity_participation = min(0.55, params["equity_part"] * (1 + 0.09 * (year - 2005)) + rng.normal(0, 0.01))
        mf_penetration = equity_participation * (0.7 + rng.normal(0, 0.05))
        rental_yield = max(1.2, 3.2 - 0.6 * (land_index / 100 - 1) / max(year - 2004, 1) + rng.normal(0, 0.15))
        housing_inventory_months = max(3, 14 - 8 * (gdp_growth - land_growth + 0.05) + rng.normal(0, 1.2))
        construction_activity = max(0, 100 * (1 + land_growth * 1.5 + rng.normal(0, 0.05)))
        migration_net = (0.025 if archetype in ("ncr_speculative", "it_services_metro", "metro_coastal") else
                          (-0.008 if archetype == "agrarian_interior" else 0.008)) + rng.normal(0, 0.005)
        manufacturing_intensity = (0.34 if archetype == "industrial_diversified" else
                                    0.12 if archetype in ("it_services_metro", "metro_coastal") else 0.20) + rng.normal(0, 0.02)
        circle_rate_gap = max(-0.1, min(0.9, (land_index / 100 - gdp / base_gdp) / 3 + rng.normal(0, 0.05)))

        rows.append(dict(
            district=name, state=state, lat=lat, lon=lon, archetype=archetype, year=year,
            gdp_cr=round(gdp, 1),
            gdp_growth_pct=round(gdp_growth * 100, 2),
            land_index=round(land_index, 2),
            land_growth_pct=round(land_growth * 100, 2),
            bank_credit_cr=round(credit, 1),
            credit_growth_pct=round(credit_growth * 100, 2),
            housing_loans_cr=round(housing_loans, 1),
            msme_loans_cr=round(msme_loans, 1),
            nbfc_penetration_pct=round(nbfc_penetration * 100, 2),
            population_lakh=round(pop, 2),
            demat_accounts_lakh=round(demat, 3),
            equity_participation_pct=round(equity_participation * 100, 2),
            mf_penetration_pct=round(mf_penetration * 100, 2),
            gst_collection_cr=round(gst, 1) if not np.isnan(gst) else None,
            nightlight_radiance=round(nightlight, 2),
            rental_yield_pct=round(rental_yield, 2),
            housing_inventory_months=round(housing_inventory_months, 1),
            construction_activity_index=round(construction_activity, 1),
            net_migration_rate_pct=round(migration_net * 100, 2),
            manufacturing_intensity=round(max(0.02, manufacturing_intensity), 3),
            circle_rate_gap=round(circle_rate_gap, 3),
        ))
    return rows


def build_panel():
    all_rows = []
    for d in DISTRICTS:
        all_rows.extend(simulate_district(*d))
    df = pd.DataFrame(all_rows)

    # ---- Derived indices --------------------------------------------------
    # Land Financialization Ratio (LFR): land appreciation CAGR / income (GDP) growth CAGR,
    # computed on trailing 3yr smoothed growth to avoid single-year noise dominating.
    df = df.sort_values(["district", "year"]).reset_index(drop=True)
    df["land_growth_3y"] = df.groupby("district")["land_growth_pct"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["gdp_growth_3y"] = df.groupby("district")["gdp_growth_pct"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["LFR"] = (df["land_growth_3y"] / df["gdp_growth_3y"].replace(0, np.nan)).clip(-5, 8)

    # Credit-to-Land Multiplier: ₹ of land value appreciation per ₹1 of NEW bank credit
    df["credit_delta_cr"] = df.groupby("district")["bank_credit_cr"].diff()
    df["land_value_delta_cr"] = df.groupby("district").apply(
        lambda g: (g["land_index"].diff() / 100) * g["gdp_cr"] * 1.8  # land stock proxy ~1.8x GDP
    ).reset_index(level=0, drop=True)
    df["credit_to_land_multiplier"] = (df["land_value_delta_cr"] / df["credit_delta_cr"].replace(0, np.nan)).clip(-5, 10)

    # Capital Allocation Efficiency: share of new credit plausibly going to productive
    # (manufacturing/MSME) activity vs land/speculative absorption — modeled as inverse
    # function of LFR and housing-loan share of credit growth.
    df["housing_loan_share"] = df["housing_loans_cr"] / df["bank_credit_cr"]
    df["capital_allocation_efficiency"] = (
        100 * (1 - 0.55 * df["housing_loan_share"] - 0.18 * (df["LFR"].clip(0, 5) / 5))
    ).clip(5, 95)

    # Asset Inflation Index vs CPI proxy (assume CPI ~ historical India series, simplified)
    cpi_proxy = {y: v for y, v in zip(YEARS, [4.2, 6.4, 6.4, 8.3, 10.9, 11.9, 8.9, 9.3, 10.2, 9.5,
                                                5.9, 4.9, 4.5, 3.6, 3.4, 4.8, 6.2, 5.5, 6.7, 5.4, 4.8, 4.5])}
    df["cpi_pct"] = df["year"].map(cpi_proxy)
    df["wealth_inflation_pct"] = (df["land_growth_pct"] * 0.5 + df["equity_participation_pct"].diff().fillna(0) * 8 +
                                   df["credit_growth_pct"] * 0.15)
    df["inflation_gap_pct"] = df["wealth_inflation_pct"] - df["cpi_pct"]

    # Urban Wealth Effect proxy: consumption-correlated response to land appreciation
    df["wealth_effect_score"] = (
        0.4 * df["land_growth_3y"].clip(-10, 40) +
        0.3 * df["equity_participation_pct"] +
        0.3 * (df["demat_accounts_lakh"] / df["population_lakh"] * 100)
    ).clip(0, 100)

    df = df.fillna(0)
    return df


def build_geojson_lite(df):
    """Lightweight district point registry for the frontend map (not true polygons)."""
    latest = df[df.year == df.year.max()]
    feats = []
    for _, r in latest.iterrows():
        feats.append(dict(
            district=r.district, state=r.state, lat=r.lat, lon=r.lon,
            archetype=r.archetype, LFR=round(r.LFR, 2),
            gdp_cr=r.gdp_cr, land_index=round(r.land_index, 1),
        ))
    return feats


if __name__ == "__main__":
    panel = build_panel()
    panel.to_csv("isfo_panel.csv", index=False)
    print(f"Panel built: {panel.shape[0]} rows, {panel.district.nunique()} districts, {panel.year.nunique()} years")

    geo = build_geojson_lite(panel)
    with open("isfo_districts_latest.json", "w") as f:
        json.dump(geo, f, indent=2)
    print(f"Latest snapshot written: {len(geo)} districts")
