from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

DATASET_URL = (
    "https://raw.githubusercontent.com/venkata-sreeram/Chronic-Kidney-Disease-Prediction/"
    "main/Python%20Notebooks/kidney_disease.csv"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "kidney_disease.csv"


def ensure_dataset() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        response = requests.get(DATASET_URL, timeout=30)
        response.raise_for_status()
        DATA_PATH.write_bytes(response.content)
    return DATA_PATH


def load_dataset() -> pd.DataFrame:
    path = ensure_dataset()
    df = pd.read_csv(path)

    if "classification" in df.columns:
        df = df.rename(columns={"classification": "target"})

    if "id" in df.columns:
        df = df.drop(columns=["id"], errors="ignore")

    df["target"] = df["target"].astype(str).str.strip().str.lower().str.replace(" ", "", regex=False)
    df["target"] = df["target"].replace({"ckd": 1, "notckd": 0, "notckd.": 0})

    if df["target"].isna().any():
        missing_rows = df[df["target"].isna()].index
        raise ValueError(f"Unexpected target values at rows: {missing_rows.tolist()}")

    return df
