"""Central configuration for the Flash Flood Risk project.

Every script, the Flask app and the tests import paths, feature schema and
random seeds from here, so training and inference always share one schema.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "predictions.db"

RAW_DATA_FILE = RAW_DIR / "synthetic_flash_flood_events.csv"
CLEAN_DATA_FILE = PROCESSED_DIR / "clean_flash_flood_events.csv"

RANDOM_STATE = 42
N_SAMPLES = 6000

# ---- Feature schema (shared by training, API and UI) -----------------------
NUMERIC_FEATURES = [
    "rainfall_intensity_mm_hr",
    "cumulative_rainfall_mm",
    "slope_deg",
    "elevation_m",
    "soil_moisture_pct",
    "drainage_density_km_km2",
    "distance_from_river_m",
    "temperature_c",
    "previous_flood_count",
]
CATEGORICAL_FEATURES = ["soil_type", "land_use"]
INPUT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

SOIL_TYPES = ["sandy", "loamy", "silty", "clay", "rocky"]
LAND_USES = ["forest", "grassland", "agriculture", "urban", "barren"]
CATEGORY_VALUES = {"soil_type": SOIL_TYPES, "land_use": LAND_USES}

CLASS_TARGET = "risk_level"
REGRESSION_TARGET = "surface_runoff_mm"
RISK_LABELS = ["Low", "Moderate", "High", "Very High"]

# Physically plausible ranges. Values outside are treated as sensor/entry
# errors during cleaning and rejected by the prediction API.
FEATURE_RANGES = {
    "rainfall_intensity_mm_hr": (0.0, 200.0),
    "cumulative_rainfall_mm": (0.0, 800.0),
    "slope_deg": (0.0, 75.0),
    "elevation_m": (0.0, 6000.0),
    "soil_moisture_pct": (0.0, 70.0),
    "drainage_density_km_km2": (0.1, 10.0),
    "distance_from_river_m": (0.0, 10000.0),
    "temperature_c": (-20.0, 45.0),
    "previous_flood_count": (0, 10),
}

FEATURE_META = {
    "rainfall_intensity_mm_hr": {"label": "Rainfall intensity", "unit": "mm/hr", "step": 0.5, "default": 35.0,
                                  "help": "Peak hourly rainfall rate during the event."},
    "cumulative_rainfall_mm": {"label": "Cumulative rainfall (event)", "unit": "mm", "step": 1, "default": 110.0,
                                "help": "Total rainfall over the storm event."},
    "slope_deg": {"label": "Slope angle", "unit": "degrees", "step": 0.5, "default": 22.0,
                  "help": "Mean terrain slope of the site catchment."},
    "elevation_m": {"label": "Elevation", "unit": "m a.s.l.", "step": 10, "default": 1500.0,
                    "help": "Site elevation above mean sea level."},
    "soil_moisture_pct": {"label": "Antecedent soil moisture", "unit": "% vol.", "step": 0.5, "default": 28.0,
                          "help": "Volumetric soil water content before the storm."},
    "drainage_density_km_km2": {"label": "Drainage density", "unit": "km/km²", "step": 0.1, "default": 2.6,
                                 "help": "Total stream length per unit catchment area."},
    "distance_from_river_m": {"label": "Distance from river", "unit": "m", "step": 10, "default": 600.0,
                              "help": "Horizontal distance to the nearest stream channel."},
    "temperature_c": {"label": "Air temperature", "unit": "°C", "step": 0.5, "default": 18.0,
                      "help": "Air temperature at the time of the event."},
    "previous_flood_count": {"label": "Previous floods (10 yr)", "unit": "count", "step": 1, "default": 1,
                             "help": "Number of recorded floods at the site in the previous 10 years."},
    "soil_type": {"label": "Soil type", "unit": "", "default": "loamy",
                  "help": "Dominant soil texture (mapped to a hydrologic soil group)."},
    "land_use": {"label": "Land use", "unit": "", "default": "grassland",
                 "help": "Dominant land cover of the catchment."},
}

# Split proportions (train / validation / test)
TEST_SIZE = 0.20
VAL_SIZE = 0.20  # fraction of the full dataset

DISCLAIMER = ("Educational decision-support prototype trained on clearly labelled synthetic data. "
              "It is NOT an officially validated flood forecasting or emergency warning system. "
              "Always follow guidance from your national meteorological and disaster-management authorities.")

DEVELOPER = {
    "name": "Cherry",
    "programme": "B.Tech, Artificial Intelligence & Machine Learning (Third Year)",
    "course": "Supervised Machine Learning (Units I-IV)",
    "note": "Edit DEVELOPER in config.py to add your institution, roll number and guide.",
}
