"""Dataset loading and cleaning for the Energy Predictor.

The original notebook read a local file ``/content/household_power_consumption.txt``
(the UCI "Individual household electric power consumption" dataset, also mirrored on
Kaggle: uciml/electric-power-consumption-data-set).

This module makes the project reproducible for *anyone*: if the raw file is not
present locally, it is downloaded automatically from the UCI archive. The cleaning
steps mirror the notebook exactly.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

# Official UCI source for the dataset used in the notebook.
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
RAW_FILENAME = "household_power_consumption.txt"

# Columns that arrive as strings and contain "?" for missing values.
NUMERIC_COLS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
]

# Where cached data lives (repo_root/data).
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def download_raw(dest: Path | None = None) -> Path:
    """Download and extract the raw dataset if it is not already present."""
    dest = dest or (DATA_DIR / RAW_FILENAME)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest

    print(f"Downloading dataset from {DATA_URL} ...")
    resp = requests.get(DATA_URL, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        with zf.open(RAW_FILENAME) as src, open(dest, "wb") as out:
            out.write(src.read())
    print(f"Saved raw dataset to {dest}")
    return dest


def load_clean_raw(path: Path | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load the file and apply only the base cleaning (notebook cells 1-8).

    Reads the ';'-separated file, replaces "?" with 0 in the numeric columns and
    casts them to float. No feature engineering yet - shared by both the faithful
    pipeline and the compact serving model.
    """
    if path is None:
        path = download_raw()

    df = pd.read_csv(path, sep=";", header=0, nrows=nrows, low_memory=False)
    for col in NUMERIC_COLS:
        df[col] = df[col].replace("?", 0).astype("float64")
    return df


def load_clean(path: Path | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load, clean, and engineer the features used by the serving model.

    Steps (from the notebook):
      * base cleaning via :func:`load_clean_raw`
      * parse ``Time`` -> ``Hour``
      * derive the target ``Energy_Consumed = Global_active_power * Hour``
      * engineer the interaction features used by the final model
    """
    df = load_clean_raw(path, nrows=nrows)

    # Time -> Hour (notebook cell 18).
    df["Hour"] = pd.to_datetime(df["Time"], format="%H:%M:%S").dt.hour

    # Target (notebook cell 20).
    df["Energy_Consumed"] = df["Global_active_power"] * df["Hour"]

    # Interaction features used by the final model (notebook cell 27).
    df["Global_active_power Global_intensity"] = (
        df["Global_active_power"] * df["Global_intensity"]
    )
    df["Global_intensity^2"] = df["Global_intensity"] * df["Global_intensity"]

    return df
