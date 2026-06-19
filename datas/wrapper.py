from pathlib import Path

import kagglehub
import pandas as pd

DATASET_SLUG = "saurabhshahane/seoul-bike-sharing-demand-prediction"
CSV_FILE = "SeoulBikeData.csv"
OUTPUT_FILE = "seoul_bike_clean.csv"

COLUMN_RENAME = {
    "Date": "date",
    "Rented Bike Count": "rented_bike_count",
    "Hour": "hour",
    "Temperature(°C)": "temperature_c",
    "Humidity(%)": "humidity_pct",
    "Wind speed (m/s)": "wind_speed_ms",
    "Visibility (10m)": "visibility_10m",
    "Dew point temperature(°C)": "dew_point_temp_c",
    "Solar Radiation (MJ/m2)": "solar_radiation_mj",
    "Rainfall(mm)": "rainfall_mm",
    "Snowfall (cm)": "snowfall_cm",
    "Seasons": "season",
    "Holiday": "is_holiday",
    "Functioning Day": "is_functioning_day",
}

SEASON_MAP = {"Spring": 1, "Summer": 2, "Autumn": 3, "Winter": 4}

COLUMN_ORDER = [
    "date", "year", "month", "day", "hour",
    "day_of_week", "day_name", "is_weekend",
    "season",
    "rented_bike_count",
    "temperature_c", "dew_point_temp_c", "humidity_pct",
    "wind_speed_ms", "visibility_10m",
    "solar_radiation_mj", "rainfall_mm", "snowfall_cm",
    "is_holiday", "is_functioning_day",
]


def load_dataset() -> pd.DataFrame:
    dataset_path = kagglehub.dataset_download(DATASET_SLUG)
    csv_path = Path(dataset_path) / CSV_FILE
    print(f"Dataset path: {dataset_path}")
    return pd.read_csv(csv_path, encoding="latin1")


def clean_and_rename(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=COLUMN_RENAME)

    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")

    df["is_holiday"] = (df["is_holiday"] == "Holiday").astype(int)
    df["is_functioning_day"] = (df["is_functioning_day"] == "Yes").astype(int)
    df["season"] = df["season"].map(SEASON_MAP).astype(int)

    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek  # 0=Monday, 6=Sunday
    df["day_name"] = df["date"].dt.day_name()
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df


def validate(df: pd.DataFrame) -> None:
    null_counts = df.isnull().sum()
    assert null_counts.sum() == 0, f"Nulls found:\n{null_counts[null_counts > 0]}"

    dupes = df.duplicated(subset=["date", "hour"]).sum()
    assert dupes == 0, f"{dupes} duplicate (date, hour) rows"

    assert df["humidity_pct"].between(0, 100).all(), "humidity_pct out of [0, 100]"
    assert (df["rented_bike_count"] >= 0).all(), "negative rented_bike_count"
    assert df["hour"].between(0, 23).all(), "hour out of [0, 23]"
    assert df["season"].isin([1, 2, 3, 4]).all(), "invalid season value"
    assert df["is_holiday"].isin([0, 1]).all(), "is_holiday not binary"
    assert df["is_functioning_day"].isin([0, 1]).all(), "is_functioning_day not binary"

    # All zero-rental rows must be non-functioning days
    zero_on_functioning = ((df["rented_bike_count"] == 0) & (df["is_functioning_day"] == 1)).sum()
    assert zero_on_functioning == 0, (
        f"{zero_on_functioning} zero-rental rows on functioning days — investigate"
    )

    non_functioning = (df["is_functioning_day"] == 0).sum()
    print(
        f"Validation passed. Shape: {df.shape} | "
        f"Non-functioning day rows: {non_functioning} (filter before regression training)"
    )


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = clean_and_rename(df)
    df = add_time_features(df)
    df = df[COLUMN_ORDER]
    validate(df)
    return df


def main():
    raw_df = load_dataset()
    clean_df = preprocess(raw_df)

    output_path = Path(__file__).with_name(OUTPUT_FILE)
    clean_df.to_csv(output_path, index=False)

    print(f"Saved to: {output_path}")
    print(clean_df.dtypes)
    print(clean_df.head())


if __name__ == "__main__":
    main()
