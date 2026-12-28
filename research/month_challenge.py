"""$1,000, one month, goal +$100: how often would the live rules have made it? (docs/RESEARCH.md section 14)

    python research/exness_data.py <clone>      # once: the 15-minute bars
    python research/month_challenge.py          # writes results/month_challenge.json

A month (31 days) starts on every business day. Positions come from the same code as the dashboard, sized as in
paper/plan.json (3% risk, a minimum lot allowed up to 6%, else skipped) or with fixed lots; the account is marked to
market every 15 minutes: at +$100 everything is closed and the month is won, at -$200 it is stopped. What a 0.01 lot loses at its stop is set to today's price level (gold $33.5, silver $36.0 at a
typical stop) and scaled with how wide each stop was compared with the last 60 trades, so old years count at today's size.
`windows()` repeats it with the paper account itself (goldsignal/paper.py) at the prices of the time, 2025/4-2026/11.
"""
from __future__ import annotations

import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
warnings.filterwarnings("ignore")

import exness_data  # noqa: E402
from goldsignal import strategy as S  # noqa: E402
from goldsignal.active import mode_rules, run_mode  # noqa: E402
from goldsignal.instruments import INSTRUMENTS  # noqa: E402
from goldsignal.paper import PaperPlan, replay  # noqa: E402
from goldsignal.plans import Clock  # noqa: E402

Q, EPOCH = pd.Timedelta(minutes=15), pd.Timestamp("2010-01-01", tz="UTC")
STOP_USD = {"XAUUSD": 33.5, "XAGUSD": 36.0}
HORIZON = 31 * 96
SPANS = {"2017-2026": ("2017-01-01", "2026-11-23"), "2023-2026": ("2023-01-01", "2026-11-23")}


def trades(df: pd.DataFrame, sym: str, mode: str, **change) -> pd.DataFrame:
    inst = INSTRUMENTS[sym]
    r = replace(mode_rules(inst, mode, True), **change)
    px = df["open"].to_numpy(float)
    f = S.compute_features(df, params=r.params)
    tr = run_mode(df, f, r, px * inst.spread_pct, px * inst.slip_pct, swap=True, clock=Clock.build(df.index))
    return tr[tr["reason"] != "end"].reset_index(drop=True)


def paths(df: pd.DataFrame, tr: pd.DataFrame, sym: str) -> dict:
    """Every trade with its open profit (R) bar by bar: at the best price, the worst price and the close of each bar."""
    inst = INSTRUMENTS[sym]
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    tix = ((df.index - EPOCH) // Q).to_numpy().astype(np.int64)
    usual = (tr["risk"] / tr["entry"]).rolling(60, min_periods=10).median().bfill()
    out: dict[str, list] = {k: [] for k in ("t0", "t1", "R", "usd", "best", "worst", "close", "tt")}
    off = [0]
    for k, r in enumerate(tr.itertuples()):
        a, b = r.sig_i + 1, r.exit_i
        s = slice(a, b + 1)
        if r.dir > 0:
            path3 = h[s] - r.entry, l[s] - r.entry, c[s] - r.entry
        else:
            sp = c[s] * inst.spread_pct
            path3 = r.entry - l[s] - sp, r.entry - h[s] - sp, r.entry - c[s] - sp
        for key, v in zip(("best", "worst", "close"), path3):
            out[key].append(v / r.risk)
        out["tt"].append(tix[s])
        off.append(off[-1] + b + 1 - a)
        out["t0"].append(tix[a]); out["t1"].append(tix[b]); out["R"].append(r.R)
        out["usd"].append(STOP_USD[sym] * float(np.clip((r.risk / r.entry) / usual.iloc[k], 0.5, 2.5)))
    p = {k: np.asarray(out[k]) for k in ("t0", "t1", "R", "usd")}
    p.update({k: np.concatenate(out[k]) for k in ("best", "worst", "close", "tt")}, off=np.asarray(off), sym=np.full(len(tr), 0 if sym == "XAUUSD" else 1))
    return p


def merge(ps: list[dict]) -> dict:
    """Trades of several markets in one time order."""
    o = np.argsort(np.concatenate([p["t0"] for p in ps]), kind="stable")
    base = np.cumsum([0] + [p["off"][-1] for p in ps[:-1]])
    st = np.concatenate([p["off"][:-1] + b for p, b in zip(ps, base)])[o]
    en = np.concatenate([p["off"][1:] + b for p, b in zip(ps, base)])[o]
    idx = np.concatenate([np.arange(a, b) for a, b in zip(st, en)])
    out = {k: np.concatenate([p[k] for p in ps])[o] for k in ("t0", "t1", "R", "usd", "sym")}
    out.update({k: np.concatenate([p[k] for p in ps])[idx] for k in ("best", "worst", "close", "tt")}, off=np.r_[0, np.cumsum(en - st)])
    return out


@njit(cache=True)
def sim(starts, horizon, t0, t1, R, usd, sym, best, worst, close, tt, off, units, risk, cap, target, floor_, out):
    """Result ($) of a month from each start. units > 0: fixed 0.01 lots; else sized from `risk` and `cap` of the equity.
    Two markets never count their best prices at the same moment."""
    n = len(t0)
    act = np.zeros(16, np.int64)
    un = np.zeros(16)
    for si in range(len(starts)):
        s = starts[si]; e = s + horizon
        k = np.searchsorted(t0, s); closed = 0.0; na = 0; ntr = 0; t = s
        while True:
            if na == 0:
                if k >= n or t0[k] >= e:
                    break
                t = t0[k]
            while k < n and t0[k] == t and t < e:
                eq = 1000.0 + closed
                u = units if units > 0 else np.floor(risk * eq / usd[k] + 1e-9)
                if units <= 0 and u < 1 and usd[k] <= cap * eq:
                    u = 1.0
                if u >= 1 and na < 16 and (units > 0 or usd[k] <= cap * eq):
                    act[na] = k; un[na] = u; na += 1; ntr += 1
                k += 1
            b0 = closed; b1 = closed; low = closed; now = closed
            for q in range(na):
                j = act[q]; m = off[j] + np.searchsorted(tt[off[j]:off[j + 1]], t); w = usd[j] * un[q]
                if m < off[j + 1] and tt[m] == t:
                    if t == t1[j]:
                        b0 += R[j] * w; b1 += R[j] * w; low += R[j] * w; now += R[j] * w
                    else:
                        b0 += (best[m] if sym[j] == 0 else close[m]) * w
                        b1 += (best[m] if sym[j] == 1 else close[m]) * w
                        low += worst[m] * w; now += close[m] * w
                else:                                       # this market has no bar now: its last close
                    v = close[max(min(m, off[j + 1] - 1) - 1, off[j])] * w
                    b0 += v; b1 += v; low += v; now += v
            if floor_ < 0 and na > 0 and low <= floor_:
                closed = min(floor_, now) - 1.0
                break
            if target > 0 and na > 0 and max(b0, b1) >= target + 1.0:
                closed = target
                break
            q = 0
            while q < na:
                j = act[q]
                if t >= t1[j]:
                    closed += R[j] * usd[j] * un[q]; na -= 1; act[q] = act[na]; un[q] = un[na]
                else:
                    q += 1
            if target > 0 and closed >= target:
                break
            t += 1
            if t >= e:
                if na > 0:
                    closed = now
                break
        out[si, 0] = closed; out[si, 1] = ntr


def odds(p: dict, a: str, b: str, units: int = 0, risk: float = 0.03, cap: float = 0.06, target: float = 100.0, floor: float = -200.0) -> dict:
    d = pd.date_range(a, b, freq="B", tz="UTC") + pd.Timedelta(hours=10)
    st = ((d - EPOCH) // Q).to_numpy().astype(np.int64)
    out = np.zeros((len(st), 2))
    sim(st, HORIZON, p["t0"], p["t1"], p["R"], p["usd"], p["sym"], p["best"], p["worst"], p["close"], p["tt"], p["off"], float(units), float(risk), float(cap), float(target), float(floor), out)
    x = out[:, 0]
    r = {"hit": (x >= 99.99).mean(), "lose": (x < 0).mean(), "lose_100": (x <= -100).mean(), "lose_200": (x <= -199.99).mean(), "mean": x.mean(), "median": np.median(x), "trades": out[:, 1].mean()}
    return {k: round(float(v), 3 if k in ("hit", "lose", "lose_100", "lose_200") else 1) for k, v in r.items()} | {"starts": len(x)}


def windows(df: pd.DataFrame) -> pd.DataFrame:
    """The paper account itself, a new month every Monday noon, at the prices and stops of the time."""
    rows = []
    for s in pd.date_range("2025-04-07", "2026-11-23", freq="7D", tz="UTC"):
        a = s + pd.Timedelta(hours=12)
        b = a + pd.Timedelta(days=31)
        res = replay(df.loc[a - pd.Timedelta(days=150):b + pd.Timedelta(hours=1)], PaperPlan(start_utc=a.isoformat(), end_utc=b.isoformat()))
        st = res["state"]
        rows.append({"start": a.date().isoformat(), "trades": len(res["trades"]), "usd": round(float(res["equity"].iloc[-1]) - 1000, 1), "end": st["done"]["why"] if st["done"] else "-"})
    return pd.DataFrame(rows)


def main() -> None:
    gold = exness_data.load("XAUUSD")[["open", "high", "low", "close", "volume"]].loc["2011-01-01":]
    silver = exness_data.load("XAGUSD")[["open", "high", "low", "close", "volume"]].loc["2011-01-01":]
    g = paths(gold, trades(gold, "XAUUSD", "active"), "XAUUSD")
    both = merge([g, paths(silver, trades(silver, "XAGUSD", "normal"), "XAGUSD")])
    out: dict = {"how": __doc__.split("\n")[0], "setups": {}, "by_year": {}}
    for name, p, kw in (("the plan", g, {}), ("the plan, no target", g, {"target": 0.0}), ("risk 5%, cap 10%", g, {"risk": 0.05, "cap": 0.10}), ("gold 0.01 lot, never skipped", g, {"units": 1}),
                        ("gold 0.02 lot", g, {"units": 2}), ("gold + silver, 0.01 lot each", both, {"units": 1})):
        out["setups"][name] = {k: odds(p, *v, **kw) for k, v in SPANS.items()}
        print(name, out["setups"][name])
    for y in range(2012, 2027):
        out["by_year"][y] = odds(g, f"{y}-01-01", f"{y}-12-01" if y < 2026 else "2026-11-23")
        print(y, out["by_year"][y])
    w = windows(gold)
    for tag, x in (("2025/4-2026/11", w), ("2026", w[w["start"] >= "2026"])):
        r = {"windows": len(x), "hit": round(float((x["end"] == "account_target").mean()), 3), "lose": round(float((x["usd"] < 0).mean()), 3), "lose_100": round(float((x["usd"] <= -100).mean()), 3),
             "lose_200": round(float((x["usd"] <= -199).mean()), 3), "mean": round(float(x["usd"].mean()), 1), "median": round(float(x["usd"].median()), 1), "trades": round(float(x["trades"].mean()), 1)}
        out.setdefault("paper_account", {})[tag] = r
        print("paper account", tag, r)
    out["paper_windows"] = w.to_dict("records")
    (ROOT / "results" / "month_challenge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
