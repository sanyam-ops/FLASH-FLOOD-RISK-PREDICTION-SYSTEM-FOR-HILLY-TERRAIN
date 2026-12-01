"""Synthetic, physically-informed flash-flood event generator.

WHY SYNTHETIC?  No openly licensed, event-level dataset that pairs observed
flash-flood outcomes with all of the site parameters this project uses
(rainfall, slope, soil, drainage, land use, ...) was available to the build
environment (NASA GPM/SRTM products require Earthdata login and provide only
inputs, not flood labels).  Rather than invent "real" observations, this module
generates a SYNTHETIC dataset whose structure follows published hydrological
relationships.  Every record carries `data_origin = "synthetic"`.

Generation process (documented in docs/DATASET.md):
1.  Site terrain: elevation, slope, drainage density, distance to river,
    soil texture and land use are sampled from distributions with mild
    physical couplings (steeper, rockier ground at higher elevation; lapse-rate
    temperature 6.5 °C/km).
2.  Storm: peak intensity ~ Gamma, duration ~ LogNormal, event depth
    P = intensity x duration.
3.  Runoff (regression target): USDA SCS Curve Number method (TR-55, 1986)
    with CN from soil hydrologic group x land use, adjusted for antecedent
    moisture (SWAT CN1/CN3 relations) and slope (Sharpley & Williams, 1990),
    plus multiplicative measurement noise.
4.  Risk label (classification target): a latent hazard index combining runoff
    depth, rainfall intensity, slope, drainage density, river proximity and flood
    history plus Gaussian noise, cut at fixed quantiles into Low / Moderate /
    High / Very High.  The weights are design choices, NOT empirical estimates.
5.  Data-quality issues are injected on purpose (missing values, sentinel
    errors, duplicates) so the cleaning pipeline has real work to do.

Models trained on this data learn the generator, so their scores show the
pipeline works; they are NOT evidence of real-world forecasting skill.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import CATEGORICAL_FEATURES, LAND_USES, NUMERIC_FEATURES, RISK_LABELS, SOIL_TYPES

# Soil texture -> NRCS hydrologic soil group
SOIL_TO_HSG = {"sandy": "A", "loamy": "B", "silty": "C", "clay": "D", "rocky": "D"}

# Curve numbers for AMC-II (TR-55 Table 2-2 representative values)
CN2_TABLE = {
    "forest":      {"A": 30, "B": 55, "C": 70, "D": 77},   # woods, good condition
    "grassland":   {"A": 39, "B": 61, "C": 74, "D": 80},   # pasture, good condition
    "agriculture": {"A": 67, "B": 78, "C": 85, "D": 89},   # row crops, straight row, good
    "urban":       {"A": 61, "B": 75, "C": 83, "D": 87},   # residential 1/4 acre
    "barren":      {"A": 77, "B": 86, "C": 91, "D": 94},   # fallow / bare soil
}

# Hazard-index weights (design choices; see docstring)
HAZARD_WEIGHTS = {
    "runoff": 1.00, "intensity": 0.60, "slope": 0.50, "drainage": 0.35,
    "proximity": 0.60, "history": 0.25,
}
HAZARD_NOISE_SD = 0.12
CLASS_QUANTILES = (0.50, 0.78, 0.92)  # -> ~50% / 28% / 14% / 8%


def cn_amc_adjust(cn2: np.ndarray, soil_moisture_pct: np.ndarray) -> np.ndarray:
    """Interpolate between dry (CN1), normal (CN2) and wet (CN3) curve numbers."""
    cn1 = cn2 - (20 * (100 - cn2)) / (100 - cn2 + np.exp(2.533 - 0.0636 * (100 - cn2)))
    cn3 = cn2 * np.exp(0.00673 * (100 - cn2))
    m = np.clip(soil_moisture_pct, 0, 60)
    # 0-15 % dry -> CN1..CN2 ; 15-35 % normal ; 35-60 % wet -> CN2..CN3
    w_dry = np.clip((15 - m) / 15, 0, 1)
    w_wet = np.clip((m - 35) / 25, 0, 1)
    return cn2 - w_dry * (cn2 - cn1) + w_wet * (cn3 - cn2)


def cn_slope_adjust(cn2: np.ndarray, slope_deg: np.ndarray) -> np.ndarray:
    """Sharpley & Williams (1990) slope adjustment of CN2 (slope as m/m)."""
    cn3 = cn2 * np.exp(0.00673 * (100 - cn2))
    s = np.tan(np.radians(slope_deg))
    return (cn3 - cn2) / 3.0 * (1 - 2 * np.exp(-13.86 * s)) + cn2


def scs_runoff(p_mm: np.ndarray, cn: np.ndarray) -> np.ndarray:
    """SCS-CN direct runoff depth (mm), Ia = 0.2 S."""
    cn = np.clip(cn, 1, 99.5)
    s = 25400.0 / cn - 254.0
    ia = 0.2 * s
    q = np.where(p_mm > ia, (p_mm - ia) ** 2 / (p_mm + 0.8 * s), 0.0)
    return q


def generate(n: int = 6000, seed: int = 42, inject_quality_issues: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- terrain -----------------------------------------------------------
    elevation = rng.triangular(250, 1400, 4200, n)
    elev_n = (elevation - 250) / (4200 - 250)
    slope = np.clip(55 * rng.beta(2.0 + 1.5 * elev_n, 4.0, n) + rng.normal(0, 2, n), 0.5, 65)
    drainage = np.clip(rng.lognormal(np.log(2.2) + 0.25 * slope / 30, 0.35, n), 0.3, 8.5)
    distance = np.clip(rng.exponential(900, n), 5, 7000)
    temperature = 31 - 6.5 * elevation / 1000 + rng.normal(0, 3.0, n)

    soil_p_low = np.array([0.22, 0.32, 0.20, 0.18, 0.08])
    soil_p_high = np.array([0.15, 0.20, 0.10, 0.15, 0.40])
    soil = np.empty(n, dtype=object)
    for i in range(n):
        p = (1 - elev_n[i]) * soil_p_low + elev_n[i] * soil_p_high
        soil[i] = rng.choice(SOIL_TYPES, p=p / p.sum())
    land_p_low = np.array([0.25, 0.20, 0.30, 0.15, 0.10])
    land_p_high = np.array([0.40, 0.30, 0.05, 0.03, 0.22])
    land = np.empty(n, dtype=object)
    for i in range(n):
        p = (1 - elev_n[i]) * land_p_low + elev_n[i] * land_p_high
        land[i] = rng.choice(LAND_USES, p=p / p.sum())

    # --- storm -------------------------------------------------------------
    intensity = np.clip(rng.gamma(1.7, 15.0, n), 0.5, 180)
    duration_h = np.clip(rng.lognormal(np.log(3.0), 0.55, n), 0.5, 24)
    cumulative = np.round(np.clip(intensity * duration_h * rng.uniform(0.45, 0.85, n), 1, 750), 1)
    soil_moisture = np.clip(rng.normal(27, 10, n) + 0.03 * cumulative, 3, 60)

    # --- flood history (prior susceptibility, independent of this storm) ----
    proximity = np.exp(-distance / 700)
    hsg_d = np.isin(soil, ["clay", "rocky"]).astype(float)
    lam = np.exp(-1.3 + 1.6 * proximity + 0.25 * (drainage - 2.5) + 0.4 * hsg_d)
    prev_floods = np.clip(rng.poisson(lam), 0, 8)

    # --- runoff (regression target) ------------------------------------------
    hsg = np.array([SOIL_TO_HSG[s] for s in soil])
    cn2 = np.array([CN2_TABLE[l][g] for l, g in zip(land, hsg)], dtype=float)
    cn = cn_amc_adjust(cn_slope_adjust(cn2, slope), soil_moisture)
    q_true = scs_runoff(cumulative, cn)
    runoff = np.clip(q_true * rng.lognormal(0, 0.12, n) + rng.normal(0, 0.5, n), 0, None)
    runoff = np.minimum(np.round(runoff, 2), cumulative)  # runoff can never exceed rainfall

    # --- hazard index & class label -------------------------------------------
    w = HAZARD_WEIGHTS
    hazard = (
        w["runoff"] * np.log1p(q_true) / np.log1p(200)
        + w["intensity"] * np.minimum(intensity / 100, 1.5)
        + w["slope"] * np.sin(np.radians(slope)) / np.sin(np.radians(60))
        + w["drainage"] * (drainage - 0.3) / 8.2
        + w["proximity"] * proximity
        + w["history"] * prev_floods / 8
        + rng.normal(0, HAZARD_NOISE_SD, n)
    )
    cuts = np.quantile(hazard, CLASS_QUANTILES)
    risk_idx = np.digitize(hazard, cuts)
    risk = np.array(RISK_LABELS, dtype=object)[risk_idx]

    df = pd.DataFrame({
        "record_id": [f"SYN-{i:05d}" for i in range(n)],
        "rainfall_intensity_mm_hr": intensity.round(2),
        "cumulative_rainfall_mm": cumulative.round(1),
        "slope_deg": slope.round(2),
        "elevation_m": elevation.round(0),
        "soil_moisture_pct": soil_moisture.round(2),
        "drainage_density_km_km2": drainage.round(3),
        "distance_from_river_m": distance.round(1),
        "temperature_c": temperature.round(1),
        "previous_flood_count": prev_floods.astype(int),
        "soil_type": soil,
        "land_use": land,
        "surface_runoff_mm": runoff.round(2),
        "risk_level": risk,
        "data_origin": "synthetic",
    })

    if inject_quality_issues:
        df = _inject_quality_issues(df, rng)
    return df


def _inject_quality_issues(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    df["previous_flood_count"] = df["previous_flood_count"].astype("float64")
    # Missing completely at random
    for col, frac in [("soil_moisture_pct", 0.04), ("temperature_c", 0.03), ("drainage_density_km_km2", 0.03),
                      ("elevation_m", 0.015), ("previous_flood_count", 0.02)]:
        idx = rng.choice(n, int(frac * n), replace=False)
        df.loc[idx, col] = np.nan
    for col, frac in [("soil_type", 0.015), ("land_use", 0.015)]:
        idx = rng.choice(n, int(frac * n), replace=False)
        df.loc[idx, col] = np.nan
    # Sentinel / impossible sensor values (to be caught by domain validation)
    idx = rng.choice(n, 20, replace=False)
    df.loc[idx, "rainfall_intensity_mm_hr"] = 999.0
    idx = rng.choice(n, 12, replace=False)
    df.loc[idx, "elevation_m"] = -9999.0
    idx = rng.choice(n, 10, replace=False)
    df.loc[idx, "slope_deg"] = -1.0
    idx = rng.choice(n, 8, replace=False)
    df.loc[idx, "soil_moisture_pct"] = 150.0
    # Exact duplicate rows (e.g. double-ingested records)
    dup = df.sample(int(0.01 * n), random_state=7)
    df = pd.concat([df, dup], ignore_index=True)
    return df.sample(frac=1.0, random_state=11).reset_index(drop=True)


if __name__ == "__main__":
    d = generate()
    print(d.head())
    print(d["risk_level"].value_counts(normalize=True))
    print(d["surface_runoff_mm"].describe())
