"""
Mapping hasil model -> bahasa bisnis.

Run: python business_report.py
Butuh:
  datas/seoul_bike_clean.csv          (dari main.py)
  outputs/models/random_forest.joblib (dari train.py)

Output:
  outputs/plots/business_summary.png  (dashboard 4 grafik)
  outputs/business_insights.csv       (angka pendorong utama)
  print ringkasan ke terminal

Tim cukup ubah dictionary di bagian "KONFIGURASI MAPPING" untuk:
  - ganti label teknis -> istilah bisnis
  - kelompokkan fitur (mis. hour_sin + hour_cos = "Jam")
  - atur ambang batas (suhu, jam puncak, dll)
"""

import sys
import time
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR / "models"))
from features import build_features  # noqa: E402

# ======================================================================
# KONFIGURASI MAPPING  (tim edit di sini)
# ======================================================================

# Nama musim: kode angka -> label bisnis
SEASON_LABELS = {1: "Semi", 2: "Panas", 3: "Gugur", 4: "Dingin"}

# Fitur teknis model -> istilah bisnis.
# Beberapa fitur teknis digabung jadi 1 pendorong bisnis (lihat FEATURE_GROUPS).
FEATURE_TO_BUSINESS = {
    "temperature_c": "Suhu",
    "dew_point_temp_c": "Suhu",          # gabung ke Suhu
    "hour_sin": "Jam (pola harian)",
    "hour_cos": "Jam (pola harian)",
    "month_sin": "Musim/Bulan",
    "month_cos": "Musim/Bulan",
    "season_2": "Musim/Bulan",
    "season_3": "Musim/Bulan",
    "season_4": "Musim/Bulan",
    "dow_sin": "Hari dalam minggu",
    "dow_cos": "Hari dalam minggu",
    "solar_radiation_mj": "Sinar matahari",
    "humidity_pct": "Kelembapan",
    "rainfall_mm": "Hujan",
    "snowfall_cm": "Salju",
    "wind_speed_ms": "Angin",
    "visibility_10m": "Jarak pandang",
    "is_weekend": "Akhir pekan",
    "is_holiday": "Hari libur",
    "day": "Tanggal",
}

# Ambang batas untuk narasi bisnis
TEMP_BINS = [-20, 0, 10, 20, 30, 40]
TEMP_LABELS = ["<0C", "0-10C", "10-20C", "20-30C", ">30C"]
MORNING_PEAK = (7.5, 9.5)   # area shading grafik (jam berangkat kerja)
EVENING_PEAK = (16.5, 19.5)  # jam pulang kerja

# ======================================================================


def load_inputs():
    df = pd.read_csv(BASE_DIR / "datas" / "seoul_bike_clean.csv", parse_dates=["date"])
    model = joblib.load(BASE_DIR / "outputs" / "models" / "random_forest.joblib")
    return df, model


def working_days(df: pd.DataFrame) -> pd.DataFrame:
    """Hanya hari operasional (sewa nol pada hari non-operasional = bukan sinyal)."""
    return df[df["is_functioning_day"] == 1].copy()


# ---------- 1. Angka bisnis dari data mentah ----------

def demand_by_hour(d: pd.DataFrame) -> pd.Series:
    return d.groupby("hour")["rented_bike_count"].mean()


def demand_by_season(d: pd.DataFrame) -> pd.Series:
    s = d.groupby("season")["rented_bike_count"].mean()
    s.index = s.index.map(SEASON_LABELS)
    return s.sort_values(ascending=False)


def demand_by_temp(d: pd.DataFrame) -> pd.Series:
    d = d.copy()
    d["temp_bin"] = pd.cut(d["temperature_c"], bins=TEMP_BINS, labels=TEMP_LABELS)
    return d.groupby("temp_bin", observed=True)["rented_bike_count"].mean()


def demand_by_rain(d: pd.DataFrame) -> pd.Series:
    d = d.copy()
    d["rain"] = np.where(d["rainfall_mm"] > 0, "Hujan", "Kering")
    return d.groupby("rain")["rented_bike_count"].mean().reindex(["Kering", "Hujan"])


# ---------- 2. Mapping pendorong model -> bisnis ----------

def driver_ranking(model, feature_names: list) -> pd.DataFrame:
    """
    Ubah feature_importances_ model jadi peringkat pendorong bisnis.
    Fitur teknis yang punya label sama (mis. hour_sin + hour_cos) dijumlahkan,
    karena bagi bisnis itu satu konsep ("Jam").
    """
    raw = pd.Series(model.feature_importances_, index=feature_names)
    business = raw.groupby(raw.index.map(FEATURE_TO_BUSINESS)).sum()
    business = business.sort_values(ascending=False)
    out = (business * 100).round(1).reset_index()
    out.columns = ["pendorong", "bobot_persen"]
    return out


# ---------- 3. Akurasi model -> kalimat bisnis ----------

def accuracy_to_business(mae: float, avg_demand: float) -> str:
    pct = mae / avg_demand * 100
    return (
        f"Prediksi rata-rata meleset +/-{mae:.0f} sepeda per jam "
        f"(~{pct:.0f}% dari rata-rata {avg_demand:.0f}). "
        "Cukup untuk keputusan ramai/sepi & alokasi armada; "
        "belum untuk janji angka pasti."
    )


# ---------- 4. Dashboard ----------

def build_dashboard(d: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Seoul Bike Sharing — Ringkasan Bisnis", fontsize=15, fontweight="bold")

    by_hour = demand_by_hour(d)
    axes[0, 0].bar(by_hour.index, by_hour.values, color="steelblue")
    axes[0, 0].axvspan(*MORNING_PEAK, color="orange", alpha=0.2)
    axes[0, 0].axvspan(*EVENING_PEAK, color="red", alpha=0.2)
    axes[0, 0].set_title(f"Sewa per Jam (puncak: jam {int(by_hour.idxmax())})")
    axes[0, 0].set_xlabel("Jam")
    axes[0, 0].set_ylabel("Sepeda disewa")

    bs = demand_by_season(d)
    ratio = bs.max() / bs.min()
    axes[0, 1].bar(bs.index, bs.values, color=["#2ca02c", "#ff7f0e", "#1f77b4", "#7f7f7f"])
    axes[0, 1].set_title(f"Sewa per Musim ({bs.idxmax()} {ratio:.1f}x {bs.idxmin()})")
    axes[0, 1].set_ylabel("Sepeda disewa")

    bt = demand_by_temp(d)
    axes[1, 0].bar(bt.index.astype(str), bt.values, color="tomato")
    axes[1, 0].set_title("Pengaruh Suhu (hangat = ramai)")
    axes[1, 0].set_ylabel("Sepeda disewa")

    br = demand_by_rain(d)
    drop_pct = (1 - br["Hujan"] / br["Kering"]) * 100
    axes[1, 1].bar(br.index, br.values, color=["#1f77b4", "#9467bd"])
    for i, v in enumerate(br.values):
        axes[1, 1].text(i, v + 15, f"{v:.0f}", ha="center", fontweight="bold")
    axes[1, 1].set_title(f"Hujan vs Kering (hujan turun ~{drop_pct:.0f}%)")
    axes[1, 1].set_ylabel("Sepeda disewa")

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------- 5. Orkestrasi ----------

def main() -> None:
    print("=" * 55)
    print("Mapping Hasil Model -> Bahasa Bisnis")
    print("=" * 55)

    clean = BASE_DIR / "datas" / "seoul_bike_clean.csv"
    rf = BASE_DIR / "outputs" / "models" / "random_forest.joblib"
    if not clean.exists() or not rf.exists():
        print("\nERROR: data atau model belum ada.")
        print("Jalankan dulu: python main.py  lalu  python train.py")
        sys.exit(1)

    t0 = time.time()
    df, model = load_inputs()
    d = working_days(df)

    # Pendorong dari model
    _, X_test, _, y_test, names = build_features(df)
    drivers = driver_ranking(model, names)

    # Akurasi -> bahasa bisnis
    preds = model.predict(X_test).clip(min=0)
    mae = np.mean(np.abs(y_test - preds))
    sentence = accuracy_to_business(mae, d["rented_bike_count"].mean())

    # Dashboard
    plots_dir = BASE_DIR / "outputs" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    chart_path = plots_dir / "business_summary.png"
    build_dashboard(d, chart_path)

    # Simpan tabel pendorong
    insights_path = BASE_DIR / "outputs" / "business_insights.csv"
    drivers.to_csv(insights_path, index=False)

    # Cetak ringkasan
    print("\nPENDORONG UTAMA (model -> bisnis):")
    print(drivers.to_string(index=False))
    print(f"\nAKURASI:\n  {sentence}")
    print("\nOUTPUT:")
    print(f"  {chart_path}")
    print(f"  {insights_path}")
    print(f"\nSelesai ({time.time() - t0:.1f}s)")
    print("=" * 55)


if __name__ == "__main__":
    main()
