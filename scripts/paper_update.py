"""模擬操盤：抓最新報價 → 照規則重播帳戶 → 更新交易日誌（paper/journal/）。

    python scripts/paper_update.py              # download the feeds and update the journal
    python scripts/paper_update.py --offline    # only replay the bars already stored in paper/data

Prices (all public GitHub files, so this also runs where Dukascopy itself is blocked):
  D  github.com/mohammednour008-max/gold-m1-data    Dukascopy 1-minute BID candles, refreshed about every 6 hours -
     the feed the dashboard uses; these bars are final once stored
  H  github.com/sxy999215/xauusd-market-data        another vendor's 1-minute bars, refreshed hourly - only fills the last
     hours until D arrives (provisional), or takes over if D stops for more than 36 hours
  calendar  github.com/vilmix44/xauusd-data         ForexFactory's week, as in the dashboard; merged into paper/data/events.json
They are read as data only, checked (OHLC sanity, D against H) and stored in paper/data, so every result can be replayed.

Warm-up: paper/data/warmup_h1.csv.gz (Exness XAUUSDm hourly bid bars to 2026-11-26) and bars_15m.csv from 2026-11-27.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from goldsignal.bars import resample  # noqa: E402
from goldsignal.paper import PaperPlan, replay  # noqa: E402
from goldsignal.paper_journal import write_journal  # noqa: E402

PAPER = ROOT / "paper"
DATA, OUT = PAPER / "data", PAPER / "journal"
RAW = "https://raw.githubusercontent.com/"
D_URL = RAW + "mohammednour008-max/gold-m1-data/main/recent.json"
H_BASE = RAW + "sxy999215/xauusd-market-data/main/"
CAL_URL = RAW + "vilmix44/xauusd-data/main/calendar.json"
M1, M15 = pd.Timedelta(minutes=1), pd.Timedelta(minutes=15)
STALE = pd.Timedelta(hours=36)


def get(url: str, retries: int = 3) -> bytes:
    last = None
    for _ in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "invest-paper-journal"}), timeout=60) as r:
                return r.read()
        except Exception as e:  # network hiccup
            last = e
    raise RuntimeError(f"{url}: {last!r}")


def clean(m1: pd.DataFrame) -> pd.DataFrame:
    """Sorted, unique, sane 1-minute bars (positive prices, high / low around open and close)."""
    m1 = m1[["open", "high", "low", "close"]].astype(float).sort_index()
    m1 = m1[~m1.index.duplicated(keep="last")]
    ok = (m1 > 100).all(axis=1) & (m1["high"] >= m1[["open", "close"]].max(axis=1) - 1e-6) & (m1["low"] <= m1[["open", "close"]].min(axis=1) + 1e-6)
    return m1[ok]


def fetch_d() -> tuple[pd.DataFrame, str]:
    js = json.loads(get(D_URL))
    rows = [r for day in sorted(js["days"]) for r in js["days"][day]]
    m1 = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close"])
    m1.index = pd.to_datetime(m1.pop("t"), unit="s", utc=True)
    return clean(m1), str(js.get("updated", ""))


def fetch_h(since: pd.Timestamp) -> pd.DataFrame:
    man = json.loads(get(H_BASE + "data/manifest.json"))
    frames = []
    for fl in man["files"]:
        path = str(fl["path"])
        if path.startswith("data/1m/") and path.endswith(".csv") and pd.Timestamp(fl["end"], tz="UTC") >= since:
            txt = get(H_BASE + path).decode("utf-8").splitlines()
            x = pd.DataFrame(list(csv.DictReader(txt)))
            x.index = pd.to_datetime(x["datetime_utc"], utc=True)
            frames.append(x[["open", "high", "low", "close"]])
    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    m1 = clean(pd.concat(frames))
    return m1.iloc[:-1]                       # the last minute may still be forming


def full_bars(m1: pd.DataFrame, src: str, last_known: pd.Timestamp) -> pd.DataFrame:
    """1-minute -> 15-minute bars; a bar only counts when the feed already covers its end."""
    if m1.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "src"])
    b = resample(m1, "15min")[["open", "high", "low", "close"]]
    b = b[b.index + M15 <= last_known + M1]
    b["src"] = src
    return b


def load_bars() -> pd.DataFrame:
    p = DATA / "bars_15m.csv"
    if not p.exists():
        return pd.DataFrame(columns=["open", "high", "low", "close", "src"])
    b = pd.read_csv(p, index_col=0)
    b.index = pd.to_datetime(b.index, utc=True)
    return b


def save_bars(b: pd.DataFrame) -> None:
    x = b.copy()
    x.index = x.index.strftime("%Y-%m-%dT%H:%MZ")
    x.index.name = "time_utc"
    x.round(3).to_csv(DATA / "bars_15m.csv", lineterminator="\n")


def _closed_hours(a: pd.Timestamp, b: pd.Timestamp) -> pd.Timedelta:
    """Hours between a and b in which gold does not trade (Friday 22:00 UTC to Sunday 23:00 UTC)."""
    h = pd.date_range(a.ceil("h"), b.floor("h"), freq="h")
    shut = (h.dayofweek == 5) | ((h.dayofweek == 4) & (h.hour >= 22)) | ((h.dayofweek == 6) & (h.hour < 23))
    return pd.Timedelta(hours=int(shut.sum()))


def merge_bars(stored: pd.DataFrame, d: pd.DataFrame, h: pd.DataFrame, now: pd.Timestamp) -> tuple[pd.DataFrame, list[str]]:
    """Stored D bars never change; provisional H bars give way to D; H fills what D has not covered yet."""
    notes = []
    if len(d) and len(h):
        j = d.join(h[["close"]].rename(columns={"close": "hc"}), how="inner")
        diff = (j["close"] - j["hc"]).tail(400)
        if len(diff) and (abs(diff.median()) > 1.5 or diff.abs().quantile(0.95) > 4):
            notes.append(f"兩個報價來源差太多（中位數 {diff.median():+.2f}），這次只用 Dukascopy")
            h = h.iloc[0:0]
    src = stored["src"] if len(stored) else pd.Series(dtype=str)
    final, taken = stored[src == "D"], stored[src == "h_final"]
    parts = [x for x in (final, taken) if len(x)]
    have = pd.DatetimeIndex([], tz="UTC")
    for x in parts:
        have = have.union(x.index)
    nd = d[~d.index.isin(have)]
    if len(nd):
        parts.append(nd)
        have = have.union(nd.index)
    # provisional tail: the newest H bars, else the ones stored last time
    tail = pd.concat([x for x in (h, stored[src == "H"]) if len(x)]).assign(src="H") if len(h) or (src == "H").any() else h
    tail = tail[~tail.index.duplicated(keep="first") & ~tail.index.isin(have)]
    d_last = max((x.index[-1] for x in (final, nd) if len(x)), default=None)
    if d_last is not None:
        tail = tail[tail.index > d_last]
    if d_last is None or now - d_last > STALE + _closed_hours(d_last, now):
        tail = tail.assign(src=np.where(tail.index < now - STALE, "h_final", "H"))
        notes.append("Dukascopy 報價太久沒有更新，暫時改用第二個來源")
    if len(tail):
        parts.append(tail)
    out = pd.concat(parts).sort_index()
    return out[~out.index.duplicated(keep="first")], notes


def update_events() -> list[dict]:
    """High-impact US releases: the official schedule in events.json plus ForexFactory's current week."""
    p = DATA / "events.json"
    ev = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    try:
        new = json.loads(get(CAL_URL)).get("events", [])
    except Exception as e:
        print("calendar not refreshed:", e)
        return ev
    have = {pd.Timestamp(x["time"]) for x in ev}
    for x in new:
        if x.get("country") == "USD" and x.get("impact") == "High":
            ts = pd.Timestamp(x["date"]).tz_convert("UTC")
            if ts not in have:
                ev.append({"time": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "title": str(x.get("title", ""))[:80], "source": "ForexFactory"})
                have.add(ts)
    ev.sort(key=lambda x: x["time"])
    p.write_text(json.dumps(ev, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return ev


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    plan = PaperPlan.from_dict(json.loads((PAPER / "plan.json").read_text(encoding="utf-8")))
    now = pd.Timestamp(datetime.now(timezone.utc))
    bars, notes = load_bars(), []
    if args.offline:
        events = json.loads((DATA / "events.json").read_text(encoding="utf-8"))
    else:
        events = update_events()
        try:
            d1, upd = fetch_d()
            d = full_bars(d1, "D", d1.index[-1])
        except Exception as e:
            d, upd = pd.DataFrame(columns=["open", "high", "low", "close", "src"]), ""
            notes.append(f"Dukascopy 鏡像讀取失敗：{type(e).__name__}")
        since = (d.index[-1] if len(d) else bars.index[-1] if len(bars) else now) - pd.Timedelta(days=4)
        try:
            h1m = fetch_h(since)
            h = full_bars(h1m, "H", h1m.index[-1]) if len(h1m) else d.iloc[0:0]
        except Exception as e:
            h = pd.DataFrame(columns=["open", "high", "low", "close", "src"])
            notes.append(f"第二報價來源讀取失敗：{type(e).__name__}")
        bars, more = merge_bars(bars, d, h, now)
        notes += more
        save_bars(bars)
        print(f"feeds: Dukascopy to {d.index[-1] + M15 if len(d) else None} (updated {upd}), hourly feed to {h.index[-1] + M15 if len(h) else None}")
    warm = pd.read_csv(DATA / "warmup_h1.csv.gz", index_col=0)
    warm.index = pd.to_datetime(warm.index, utc=True)
    warm["volume"] = 0.0
    m15 = bars[["open", "high", "low", "close"]].astype(float).assign(volume=0.0)
    res = replay(m15, plan, h1_hist=warm, events=events)
    age = now - (m15.index[-1] + M15)
    res["state"].update(run_at=now, provisional=int((bars["src"] == "H").sum()), data_age_h=round(age / pd.Timedelta(hours=1), 1), notes=notes, events=events)
    s = write_journal(res, OUT, PAPER)
    print(s["headline"])
    for n in notes:
        print("注意：", n)
    return s


if __name__ == "__main__":
    main()
