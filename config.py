"""Central configuration for the Flash Flood Risk project.

Every path, column name and constant that more than one module needs lives
here, so training and the web app always agree on the feature schema.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- paths
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "predictions.db"

RAW_DATA_FILE = DATA_RAW_DIR / "Data_geo_rain_cobertura.xlsx"
CLEAN_DATA_FILE = DATA_PROCESSED_DIR / "watersheds_clean.csv"
TRAIN_FILE = DATA_PROCESSED_DIR / "train.csv"
TEST_FILE = DATA_PROCESSED_DIR / "test.csv"
METRICS_FILE = REPORTS_DIR / "metrics.json"
DATA_SUMMARY_FILE = REPORTS_DIR / "data_summary.json"
METADATA_FILE = MODELS_DIR / "metadata.json"

# ---------------------------------------------------------------- dataset
DATASET_INFO = {
    "name": "Flash flood-prone watersheds of the Aburrá Valley (Antioquia, Colombia)",
    "authors": "Laura Martinez, Nicolás Velásquez, Luis Fernando Carvajal",
    "repository": "Zenodo",
    "doi": "10.5281/zenodo.22099657",
    "url": "https://doi.org/10.5281/zenodo.22099657",
    "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "published": "2026-08-25 (version 1)",
    "paper": (
        "Rodríguez Martinez, L., Velásquez, N., Carvajal-Serna, L. F., Coy Pertuz, M. M. "
        "Identifying flash flood-prone watersheds using geomorphological and radar-derived "
        "rainfall features: a case study in Antioquia, Colombia. Natural Hazards (2026). "
        "https://doi.org/10.1007/s11069-026-08396-z"
    ),
    "file": "Data_geo_rain_cobertura.xlsx",
    "region": "Aburrá Valley and surroundings, Central Andes of Colombia (elevations ~130 m to ~3,800 m)",
    "unit_of_analysis": "One row = one watershed (catchment)",
    "label": "Clasif: 1 = flashy (watershed with documented flash flood events, 2012-2022); "
             "0 = randomly selected watershed with no documented flash flood (non-flashy)",
}

TARGET_RAW = "Clasif"
TARGET = "flashy"
ID_COL = "watershed_id"
CLASS_NAMES = ["Non-flashy", "Flashy"]

# Original (Spanish) column name -> clean English snake_case name.
COLUMN_MAP = {
    "ID": ID_COL,
    "Área [km²]": "area_km2",
    "Pendiente cauce principal [%]": "channel_slope_pct",
    "Longitud cauce principal [km]": "channel_length_km",
    "Pendiente cuenca [%]": "basin_slope_pct",
    "Longitud cuenca [km]": "basin_length_km",
    "Altura máx [m]": "elev_max_m",
    "Altura mín [m]": "elev_min_m",
    "Altura media [m]": "elev_mean_m",
    "Altura máx cauce principal [m]": "channel_elev_max_m",
    "Longitud total drenajes [km]": "total_stream_length_km",
    "Densidad de drenaje [km/km²]": "drainage_density",
    "Perímetro [km]": "perimeter_km",
    "Tc Kirpich [hr]": "tc_kirpich_h",
    "Relieve [m]": "relief_m",
    "Relación de relieve": "relief_ratio",
    "Número de Rugosidad": "ruggedness_number",
    "Factor de forma": "form_factor",
    "Índice de Melton": "melton_index",
    "Relación de elongación": "elongation_ratio",
    "Relación de circularidad": "circularity_ratio",
    "Coeficiente de compacidad": "compactness_coef",
    "Cte de mantenimiento del canal": "channel_maintenance_const",
    "P90 TWI": "twi_p90", "P75 TWI": "twi_p75", "P50 TWI": "twi_p50", "P25 TWI": "twi_p25",
    "P90 HAND": "hand_p90", "P75 HAND": "hand_p75", "P50 HAND": "hand_p50", "P25 HAND": "hand_p25",
    "P90 rDUNE": "rdune_p90", "P75 rDUNE": "rdune_p75", "P50 rDUNE": "rdune_p50", "P25 rDUNE": "rdune_p25",
    "% Arena": "sand_pct",
    "% Arcilla": "clay_pct",
    "Cond. hidráulica saturada [mm/h]": "ksat_mm_h",
    "Densidad suelo [gr/cm3]": "soil_bulk_density",
    "% Área Montaña": "mountain_area_frac",
    "Promedio P máxima horaria en un día [mm]": "rain_max_hourly_mean_mm",
    "P95 P máxima horaria en un día [mm]": "rain_max_hourly_p95_mm",
    "% promedio cuenca con lluvia convectiva en un día": "convective_area_pct",
    "Cantidad de días con lluvia convectiva": "convective_days",
    "P máx en un evento convectivo [mm/h]": "rain_max_convective_mm_h",
    "Cantidad de días con P>30mm/día": "days_rain_gt30mm",
    "Cantidad de días con P>40mm/día": "days_rain_gt40mm",
    "Cantidad de días con P>50mm/día": "days_rain_gt50mm",
    "Cantidad de horas con P>5mm/h": "hours_rain_gt5mm",
    "Cantidad de horas con P>10mm/h": "hours_rain_gt10mm",
    "Cantidad de horas con P>20mm/h": "hours_rain_gt20mm",
    "P promedio acum en 30 días [mm]": "rain_acc_30d_mm",
    "P promedio acum en 60 días [mm]": "rain_acc_60d_mm",
    "P promedio acum en 90 días [mm]": "rain_acc_90d_mm",
    "Cantidad máx de días consecutivos con lluvia": "max_consecutive_rain_days",
    "Clasif": TARGET,
}

# The 16 input features used by both models and by the prediction form.
# Chosen by hydrological reasoning (terrain steepness, drainage, soil infiltration,
# rainfall intensity and accumulation) and kept small because the dataset has 125 rows.
# Each entry: key, label, unit, group, help text.
FEATURES = [
    ("basin_slope_pct", "Basin slope", "%", "Terrain", "Average slope of the whole watershed."),
    ("channel_slope_pct", "Main channel slope", "%", "Terrain", "Slope of the main stream channel."),
    ("elev_mean_m", "Mean elevation", "m", "Terrain", "Average height of the watershed above sea level."),
    ("relief_m", "Relief", "m", "Terrain", "Highest point minus lowest point of the watershed."),
    ("melton_index", "Melton index", "m/km", "Terrain", "Relief divided by the square root of area: a ruggedness index."),
    ("area_km2", "Watershed area", "km²", "Drainage", "Size of the area that drains to the outlet."),
    ("drainage_density", "Drainage density", "km/km²", "Drainage", "Total stream length divided by area."),
    ("hand_p50", "HAND (median)", "m", "Drainage", "Median Height Above Nearest Drainage: how high land sits above streams."),
    ("twi_p50", "TWI (median)", "-", "Drainage", "Median Topographic Wetness Index: tendency of land to collect water."),
    ("sand_pct", "Sand content", "%", "Soil", "Sand fraction of the soil."),
    ("clay_pct", "Clay content", "%", "Soil", "Clay fraction of the soil."),
    ("ksat_mm_h", "Saturated hydraulic conductivity", "mm/h", "Soil", "How fast water infiltrates saturated soil."),
    ("rain_max_hourly_p95_mm", "Extreme hourly rainfall (P95)", "mm", "Rainfall", "95th percentile of the daily maximum hourly rainfall (radar)."),
    ("rain_max_convective_mm_h", "Peak convective rain intensity", "mm/h", "Rainfall", "Maximum rain rate seen in a convective storm."),
    ("hours_rain_gt20mm", "Hours with rain > 20 mm/h", "hours", "Rainfall", "Count of very intense rainfall hours in the radar record."),
    ("rain_acc_30d_mm", "Average 30-day rainfall", "mm", "Rainfall", "Average accumulated rainfall over 30 days."),
]
FEATURE_NAMES = [f[0] for f in FEATURES]
FEATURE_GROUPS = ["Terrain", "Drainage", "Soil", "Rainfall"]

# Engineered features created inside the model pipeline (see src/feature_engineering.py).
ENGINEERED_FEATURES = {
    "log_area": "log(1 + watershed area)",
    "slope_x_rain": "Basin slope × extreme hourly rainfall / 100",
}

# Hard validation limits for user input (physically plausible ranges, wider than the data).
INPUT_LIMITS = {
    "basin_slope_pct": (0, 150), "channel_slope_pct": (0, 100), "elev_mean_m": (0, 6000),
    "relief_m": (0, 6000), "melton_index": (0, 2000), "area_km2": (0.01, 5000),
    "drainage_density": (0, 20), "hand_p50": (0, 1000), "twi_p50": (0, 30),
    "sand_pct": (0, 100), "clay_pct": (0, 100), "ksat_mm_h": (0, 500),
    "rain_max_hourly_p95_mm": (0, 300), "rain_max_convective_mm_h": (0, 500),
    "hours_rain_gt20mm": (0, 10000), "rain_acc_30d_mm": (0, 5000),
}

# ---------------------------------------------------------------- modelling
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CV_REPEATS = 10

MODEL_FILES = {
    "logistic_regression": MODELS_DIR / "logistic_regression.joblib",
    "random_forest": MODELS_DIR / "random_forest.joblib",
}
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
}

# Probability of "flashy" -> risk level shown to the user.
RISK_BANDS = [
    (0.00, 0.25, "Low"),
    (0.25, 0.50, "Moderate"),
    (0.50, 0.75, "High"),
    (0.75, 1.01, "Very High"),
]

# ---------------------------------------------------------------- app
APP_TITLE = "Flash Flood Risk for Hilly Terrain"
DEVELOPER = {
    "name": "Cherry",
    "programme": "B.Tech, Artificial Intelligence and Machine Learning (Third Year)",
    "project_type": "Supervised Machine Learning course project",
}
