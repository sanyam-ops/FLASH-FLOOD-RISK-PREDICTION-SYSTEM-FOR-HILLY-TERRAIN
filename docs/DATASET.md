# Dataset documentation

## Source and licence

- **Title:** Dataset used for the analysis of the work titled: *Identifying flash flood-prone watersheds using geomorphological and radar-derived rainfall features: a case study in Antioquia, Colombia*
- **Authors:** Laura Martinez (Universidad Nacional de Colombia), Nicolás Velásquez (Florida Institute of Technology), Luis Fernando Carvajal (Universidad Nacional de Colombia)
- **Repository:** Zenodo, record 22099657, version 1, published 2026-08-25
- **DOI:** https://doi.org/10.5281/zenodo.22099657
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0). Use, modification and redistribution are allowed with attribution.
- **Related article:** Rodríguez Martinez, L., Velásquez, N., Carvajal-Serna, L. F., Coy Pertuz, M. M. (2026). *Natural Hazards*. https://doi.org/10.1007/s11069-026-08396-z (preprint: Research Square, doi:10.21203/rs.3.rs-8427645/v1)
- **Underlying thesis:** Rodríguez Martínez, L. (2023). *Análisis de las condiciones geomorfológicas y de precipitación detonantes de eventos torrenciales en cuencas del departamento de Antioquia*. MSc thesis, Universidad Nacional de Colombia, Medellín.

Downloaded on 2026-12-02 from the Zenodo API. Files in `data/raw/` are byte-identical to the published files:

| File | SHA-256 |
|---|---|
| `Data_geo_rain_cobertura.xlsx` (used) | `4921c339c885ef9f99818b73a23896fb6c09a4779db2d43af8b1a84cba16ee18` |
| `Data_geomorphology.xlsx` (not used, see below) | `544c2fd839a589976bbde9499007f7a766ef922779a86e6fe070b4c45b984e30` |

## What one row means

One row is one **watershed** (catchment) in the Aburrá Valley region of Antioquia, Colombia (Central Andes). Elevations range from about 130 m to 3,800 m, mean basin slopes from 12.5 % to 45 %: typical hilly / mountainous terrain.

## Label

`Clasif` (renamed `flashy`):

- **1 = flashy**: a watershed with documented flash flood ("torrential") events between 2012 and 2022 (68 watersheds).
- **0 = non-flashy**: a randomly selected watershed with no documented flash flood event (57 watersheds; their IDs often start with `Aleat_`, Spanish *aleatorio* = random).

According to the paper's abstract the study analysed 63 watersheds with documented events plus about 100 randomly selected watersheds; the published radar-rainfall file contains the 125 watersheds for which rainfall features were available. The exact event inventory used by the authors (likely regional disaster records) is described in the paper and thesis; we did not alter the labels.

**Why this label is legitimate supervised data:** it comes from observed, recorded flood events, assigned by the original researchers, independently of the features. This is the standard "presence / pseudo-absence" design used in flood-susceptibility studies.

## Why `Data_geomorphology.xlsx` was not used

It has 173 watersheds but **no rainfall features**. Merging would either leave rainfall missing for 48 rows or force dropping rainfall altogether. For the 125 overlapping watersheds both files carry identical labels (checked in code during exploration), so using the richer 125-row file loses nothing.

## Variables (54 predictors) and the 16 used

The original column names are in Spanish; `config.COLUMN_MAP` translates them. Groups:

- **Geomorphology (22):** area, main channel slope and length, basin slope and length, max/min/mean elevation, max channel elevation, total stream length, drainage density, perimeter, Kirpich time of concentration, relief, relief ratio, ruggedness number, form factor, Melton index, elongation ratio, circularity ratio, compactness coefficient, channel maintenance constant.
- **Topographic indices (12):** TWI, HAND and rDUNE at the 25th/50th/75th/90th percentiles.
- **Soil (5):** % sand, % clay, saturated hydraulic conductivity, bulk density, % of mountain landscape.
- **Radar rainfall (15):** mean and P95 of the daily maximum hourly rainfall, % of basin with convective rain, convective days, max convective intensity, days with >30/40/50 mm, hours with >5/10/20 mm/h, mean 30/60/90-day accumulation, max consecutive rainy days.

**The 16 model inputs** (`config.FEATURES`):

| Group | Feature | Unit | Meaning |
|---|---|---|---|
| Terrain | `basin_slope_pct` | % | Mean slope of the watershed |
| Terrain | `channel_slope_pct` | % | Slope of the main channel |
| Terrain | `elev_mean_m` | m | Mean elevation |
| Terrain | `relief_m` | m | Max − min elevation |
| Terrain | `melton_index` | m/km | Relief / √area (ruggedness) |
| Drainage | `area_km2` | km² | Watershed area |
| Drainage | `drainage_density` | km/km² | Stream length / area |
| Drainage | `hand_p50` | m | Median Height Above Nearest Drainage |
| Drainage | `twi_p50` | – | Median Topographic Wetness Index |
| Soil | `sand_pct` | % | Sand fraction |
| Soil | `clay_pct` | % | Clay fraction |
| Soil | `ksat_mm_h` | mm/h | Saturated hydraulic conductivity |
| Rainfall | `rain_max_hourly_p95_mm` | mm | P95 of daily max hourly rain |
| Rainfall | `rain_max_convective_mm_h` | mm/h | Max convective rain rate |
| Rainfall | `hours_rain_gt20mm` | h | Hours with rain > 20 mm/h |
| Rainfall | `rain_acc_30d_mm` | mm | Mean 30-day accumulation |

**Why these 16:** they cover every physical driver named in the project brief (rainfall intensity and accumulation, slope, elevation, soil, drainage, terrain wetness) and the factors highlighted by the source study (slope, relief, Melton index, HAND, rainfall intensity), while avoiding near-duplicates (e.g. P25/P75/P90 of the same index, 30/60/90-day sums that correlate > 0.99). With 125 rows, fewer inputs also means less overfitting. A check in `train.py` shows the 16-feature set scores about the same as all 54 (ROC-AUC 0.835 vs 0.822 for LR; 0.793 vs 0.806 for RF).

**Features from the brief that the dataset does not have:** land-use type, distance from river, temperature, soil moisture and previous-flood count are not in this dataset, so they are not used. HAND (height above nearest drainage) is the closest available proxy for distance from river. No values were invented.

## Quality checks (run in `train.py`)

| Check | Result |
|---|---|
| Rows × columns | 125 × 56 |
| Missing values | 0 |
| Duplicate rows / IDs | 0 / 0 |
| Negative (physically impossible) values | 0 |
| Label values | {0: 57, 1: 68} |
| IQR outliers (16 features) | 0–13 per feature; largest for hours > 20 mm/h (13), area (10), rainfall P95 (10), 30-day rain (10) |

Outliers are real extreme watersheds, not errors, so they are **kept** and only clipped at the 1st/99th percentile inside the pipeline.

## Geographic and temporal compatibility

All variables were produced by the same research team for the same watersheds: geomorphology and soil from DEM and soil maps, rainfall from the regional weather radar, and labels from events in 2012–2022. No external datasets were merged.
