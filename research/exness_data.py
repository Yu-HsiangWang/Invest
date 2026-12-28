"""Second vendor for gold and silver: Exness 1-minute BID bars -> the 15-minute files the research scripts read.

Source: github.com/Best6626840/xauusd-m1-data (public). XAUUSDm / XAGUSDm, 1-minute BID bars; gold is Exness'
own feed from 2015-08-10, before that the repository's authors calibrated Dukascopy to Exness.

    git clone --depth 1 https://github.com/Best6626840/xauusd-m1-data /tmp/exness     # about 1 GB
    python research/exness_data.py /tmp/exness                                        # writes data/exness_XAUUSD_15m.parquet ...

The files are data only: they are parsed as CSV, checked (OHLC sanity, duplicates) and never executed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from goldsignal.bars import resample  # noqa: E402

COLS = ["time_utc", "open", "high", "low", "close", "tick_volume"]


def files(src: Path, symbol: str) -> list[Path]:
    if symbol == "XAUUSD":
        return sorted((src / "data").glob("XAUUSDm_M1_20*.csv.gz")) + sorted((src / "markets" / "XAUUSDm").glob("XAUUSDm_M1_2026_12.csv.gz"))
    return sorted((src / "markets" / "XAGUSDm").glob("XAGUSDm_M1_*.csv.gz"))


def build(src: Path, symbol: str) -> pd.DataFrame:
    m1 = pd.concat([pd.read_csv(f, usecols=COLS) for f in files(src, symbol)], ignore_index=True)
    m1.index = pd.to_datetime(m1.pop("time_utc"), format="%Y-%m-%d %H:%M:%S", utc=True)
    m1 = m1[~m1.index.duplicated(keep="last")].sort_index().rename(columns={"tick_volume": "volume"}).astype(float)
    ok = (m1["high"] >= m1[["open", "close"]].max(axis=1) - 1e-9) & (m1["low"] <= m1[["open", "close"]].min(axis=1) + 1e-9)
    return resample(m1[ok], "15min")


def path(symbol: str) -> Path:
    return ROOT / "data" / f"exness_{symbol}_15m.parquet"


def load(symbol: str) -> pd.DataFrame:
    if not path(symbol).exists():
        sys.exit(f"{path(symbol)} is missing: see the top of research/exness_data.py")
    return pd.read_parquet(path(symbol))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for sym in ("XAUUSD", "XAGUSD"):
        d = build(Path(sys.argv[1]), sym)
        path(sym).parent.mkdir(exist_ok=True)
        d.to_parquet(path(sym))
        print(sym, len(d), d.index[0], "->", d.index[-1])
