# Assumes IEEE-CIS CSV at data/raw/ieee_cis.csv with Kaggle schema
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd

BASE_EVENT_TIME = datetime(2017, 12, 1, tzinfo=timezone.utc)
OUTPUT_PATH = Path("data/processed/events.jsonl")
RAW_PATH = Path("data/raw/ieee_cis.csv")
CHUNK_SIZE = 250_000
RNG = np.random.default_rng(42)


def _clean_chunk(df: pd.DataFrame) -> pd.DataFrame:
    df = df[
        [
            "TransactionDT",
            "TransactionAmt",
            "card1",
            "DeviceType",
            "ProductCD",
            "isFraud",
            "card4",
            "card6",
            "P_emaildomain",
            "addr1",
            "addr2",
        ]
    ].copy()
    df["TransactionDT"] = df["TransactionDT"].astype(np.int64)
    df["event_ts"] = df["TransactionDT"].apply(
        lambda x: (BASE_EVENT_TIME + timedelta(seconds=int(x))).isoformat()
    )
    df["TransactionAmt"] = df["TransactionAmt"].fillna(0.0).astype(np.float32)
    df["card1"] = df["card1"].astype(str)
    df["DeviceType"] = df["DeviceType"].fillna("unknown").str.lower()
    df["ProductCD"] = df["ProductCD"].fillna("unknown").str.upper()
    df["isFraud"] = df["isFraud"].fillna(0).astype(np.int8)
    df["merchant"] = (
        df["addr1"].fillna(0).astype(str)
        + "-"
        + df["addr2"].fillna(0).astype(str)
        + "-"
        + df["P_emaildomain"].fillna("na").str.lower()
    )
    df["device_id"] = (
        df["DeviceType"].fillna("unknown").str.lower()
        + "-"
        + df["card4"].fillna("xx").str.lower()
        + "-"
        + df["card6"].fillna("xx").str.lower()
    )
    df["bdi_seed"] = RNG.random(len(df))
    return df[
        [
            "event_ts",
            "TransactionDT",
            "TransactionAmt",
            "card1",
            "device_id",
            "DeviceType",
            "ProductCD",
            "isFraud",
            "merchant",
            "bdi_seed",
        ]
    ]


def _to_events(rows: Iterable[pd.Series]) -> Iterable[str]:
    for row in rows:
        payload: Dict[str, Any] = {
            "event_ts": row["event_ts"],
            "transaction_dt": int(row["TransactionDT"]),
            "amount": float(row["TransactionAmt"]),
            "card": row["card1"],
            "device": row["device_id"],
            "device_type": row["DeviceType"],
            "product_cd": row["ProductCD"],
            "is_fraud": int(row["isFraud"]),
            "merchant": row["merchant"],
            "bdi_seed": float(row["bdi_seed"]),
        }
        yield json.dumps(payload, separators=(",", ":"))


def main() -> None:
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Missing dataset at {RAW_PATH}")
    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()
    with RAW_PATH.open("rb") as f, OUTPUT_PATH.open("w", encoding="utf-8") as out:
        reader = pd.read_csv(f, chunksize=CHUNK_SIZE)
        for chunk in reader:
            cleaned = _clean_chunk(chunk)
            for event in _to_events(cleaned.itertuples(index=False)):
                out.write(event + "\n")


if __name__ == "__main__":
    main()

