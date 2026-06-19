import numpy as np
import pandas as pd

DATA_PATH = "datas/seoul_bike_clean.csv"

DROP_COLS = ["date", "day_name", "is_functioning_day", "year", "rented_bike_count"]
TARGET = "rented_bike_count"


def _cyclical(series: pd.Series, period: float) -> tuple[pd.Series, pd.Series]:
    sin = np.sin(2 * np.pi * series / period)
    cos = np.cos(2 * np.pi * series / period)
    return sin, cos


def build_features(df: pd.DataFrame) -> tuple:
    df = df[df["is_functioning_day"] == 1].copy()
    df = df.sort_values(["date", "hour"]).reset_index(drop=True)

    df["hour_sin"], df["hour_cos"] = _cyclical(df["hour"], 24)
    df["month_sin"], df["month_cos"] = _cyclical(df["month"], 12)
    df["dow_sin"], df["dow_cos"] = _cyclical(df["day_of_week"], 7)

    season_dummies = pd.get_dummies(df["season"], prefix="season", drop_first=True, dtype=int)
    df = pd.concat([df, season_dummies], axis=1)

    drop = DROP_COLS + ["hour", "month", "day_of_week", "season"]
    X = df.drop(columns=drop)
    y = df[TARGET].values

    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y[:split], y[split:]

    return X_train, X_test, y_train, y_test, list(X.columns)


def load_clean_data(base_dir: str) -> pd.DataFrame:
    path = f"{base_dir}/{DATA_PATH}"
    return pd.read_csv(path, parse_dates=["date"])
