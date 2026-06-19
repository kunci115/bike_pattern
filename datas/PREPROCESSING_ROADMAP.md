# Seoul Bike Data — Preprocessing Roadmap

**Dataset:** Seoul Bike Sharing Demand  
**Source:** Kaggle — `saurabhshahane/seoul-bike-sharing-demand-prediction`  
**Grain:** One row per (date, hour) — 8,760 rows (365 days × 24 hours)  
**DW Purpose:** Feed regression model predicting hourly bike rental demand

---

## 1. Column Mapping — Original → Cleaned

| Original | Cleaned | Notes |
|---|---|---|
| `Date` | `date` | Parsed to `datetime64` |
| `Rented Bike Count` | `rented_bike_count` | Regression **target** |
| `Hour` | `hour` | 0–23 |
| `Temperature(°C)` | `temperature_c` | |
| `Humidity(%)` | `humidity_pct` | |
| `Wind speed (m/s)` | `wind_speed_ms` | |
| `Visibility (10m)` | `visibility_10m` | |
| `Dew point temperature(°C)` | `dew_point_temp_c` | |
| `Solar Radiation (MJ/m2)` | `solar_radiation_mj` | |
| `Rainfall(mm)` | `rainfall_mm` | |
| `Snowfall (cm)` | `snowfall_cm` | |
| `Seasons` | `season` | `Spring=1, Summer=2, Autumn=3, Winter=4` |
| `Holiday` | `is_holiday` | `Holiday→1, No Holiday→0` |
| `Functioning Day` | `is_functioning_day` | `Yes→1, No→0` |

---

## 2. Derived Time Features

Added from `date` column:

| Column | Type | Description |
|---|---|---|
| `year` | int | Calendar year |
| `month` | int | 1–12 |
| `day` | int | 1–31 |
| `day_of_week` | int | 0=Monday, 6=Sunday |
| `day_name` | str | `Monday` … `Sunday` |
| `is_weekend` | int (0/1) | 1 if Saturday or Sunday |

---

## 3. What Was Intentionally NOT Done

| Skipped | Why |
|---|---|
| One-hot encoding | OHE is ML pipeline concern, not DW. DW stores raw categoricals. Encoding done at model training time. |
| `log1p(rented_bike_count)` | ML artifact. DW stores raw target. Model team decides transformation. |
| Outlier removal | No confirmed anomalies. DW keeps full history. |
| Normalization/scaling | Model-specific. Not DW's job. |
| Dropping `is_functioning_day=0` rows | Kept in data; DW team or model team decides filtering. Flag present for filtering. |

---

## 4. Quality Checks (run on every export)

All assertions run inside `validate()` before CSV is saved:

- No nulls in any column
- No duplicate `(date, hour)` pairs
- `humidity_pct` ∈ [0, 100]
- `rented_bike_count` ≥ 0
- `hour` ∈ [0, 23]
- `season` ∈ {1, 2, 3, 4}
- `is_holiday` ∈ {0, 1}
- `is_functioning_day` ∈ {0, 1}

---

## 5. Output Schema (`seoul_bike_clean.csv`)

```
date                  datetime  — primary date key
year                  int
month                 int
day                   int
hour                  int       — primary time key
day_of_week           int       — 0–6
day_name              str
is_weekend            int (0/1)
season                int       — 1–4
rented_bike_count     int       — REGRESSION TARGET
temperature_c         float
dew_point_temp_c      float
humidity_pct          int
wind_speed_ms         float
visibility_10m        int
solar_radiation_mj    float
rainfall_mm           float
snowfall_cm           float
is_holiday            int (0/1)
is_functioning_day    int (0/1)
```

---

## 6. DW Design Hints (for Adrian)

### Proposed Star Schema

**Fact table: `fact_bike_rentals`**
- `date_key` (FK → `dim_date`)
- `hour`
- `season_key` (FK → `dim_season`)
- `rented_bike_count` ← target
- All weather columns
- `is_holiday`, `is_functioning_day`

**Dimension: `dim_date`**
- `date_key` (YYYYMMDD int)
- `date`, `year`, `month`, `day`, `day_of_week`, `day_name`, `is_weekend`

**Dimension: `dim_season`**
- `season_key` (1–4)
- `season_name` (Spring/Summer/Autumn/Winter)

### Notes for Regression Pipeline

1. **Filter `is_functioning_day=0`** before training — zero rentals on non-operating days are structural zeros, not true demand signal.
2. **`season`** — keep as ordinal int or OHE at model stage. Do not treat as continuous.
3. **`hour`** — cyclical feature; consider `sin/cos` encoding at model stage to capture morning/evening symmetry.
4. **`dew_point_temp_c`** correlates strongly with `temperature_c` and `humidity_pct` — watch for multicollinearity in linear regression.
5. **Target** — `rented_bike_count` is right-skewed; model team may apply `log1p` transform at training time.

---

## 7. File Reference

| File | Description |
|---|---|
| `wrapper.py` | Preprocessing pipeline (load → clean → validate → export) |
| `seoul_bike_clean.csv` | Output: DW-ready flat file |
