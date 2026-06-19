"""
Entry point for the Seoul Bike data pipeline.
Run: python main.py
Output: datas/seoul_bike_clean.csv
"""

import sys
import time
from pathlib import Path

# Make datas/ importable from here
sys.path.insert(0, str(Path(__file__).parent / "datas"))

from wrapper import load_dataset, preprocess

OUTPUT_PATH = Path(__file__).parent / "datas" / "seoul_bike_clean.csv"


def run_pipeline() -> None:
    print("=" * 50)
    print("Seoul Bike Sharing — Data Pipeline")
    print("=" * 50)

    print("\n[1/3] Downloading dataset...")
    t0 = time.time()
    raw_df = load_dataset()
    print(f"      Raw shape: {raw_df.shape}  ({time.time() - t0:.1f}s)")

    print("\n[2/3] Preprocessing...")
    t1 = time.time()
    clean_df = preprocess(raw_df)
    print(f"      Clean shape: {clean_df.shape}  ({time.time() - t1:.1f}s)")

    print("\n[3/3] Saving output...")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(OUTPUT_PATH, index=False)
    size_kb = OUTPUT_PATH.stat().st_size / 1024
    print(f"      Saved: {OUTPUT_PATH}  ({size_kb:.0f} KB)")

    print("\n" + "=" * 50)
    print("Pipeline complete. Data ready.")
    print(f"Output: {OUTPUT_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    run_pipeline()
