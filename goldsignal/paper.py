"""模擬操盤 (paper account): the live rules, traded with a small account and a money goal.

`replay` runs the dashboard's rules (goldsignal/active.py) over real 15-minute bars from a fixed
start and keeps every order, position and trade. Same signals, stops, trailing stops, 16:45 New York
check, spread, slippage and overnight fee as the dashboard and the back-tests; on top of that:

  * lots come from plans.size_position with the account's equity (0.01 lot steps), like the dashboard;
  * account target: the moment closed + open profit reaches `target_usd`, everything is closed and
    trading stops (the goal is a fixed sum, so it is taken when it is there);
  * account stop: the same at a loss of `stop_usd`;
  * at the end of the period the open positions are closed.

Nothing here looks ahead: an order for a bar is decided from the bars closed before it, and
replaying a longer history never changes what already happened (tests/test_paper.py). When the
order inside one bar is unknown, the worse one is assumed (stop before target).

No broker is involved: this module only reads prices and writes numbers.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import strategy as S
from .active import mode_rules, stop_entry_candidates
from .instruments import INSTRUMENTS
from .news import NewsMonitor
from .plans import NY, SWAP_LONG_PCT, SWAP_SHORT_PCT, Clock, simulate_plan, size_position

M15 = pd.Timedelta(minutes=15)
REASON = {"stop": "停損", "trail": "移動停損", "eod": "收盤前檢查平倉", "account_target": "達到帳戶目標",
          "account_stop": "帳戶停損", "period_end": "期滿平倉", "open": "持倉中"}


@dataclass
class PaperPlan:
    """The rules of the game, fixed before the first trade (paper/plan.json)."""
    symbol: str = "XAUUSD"
    mode: str = "active"
    day_mode: bool = True
    start_utc: str = "2026-12-28T12:00:00Z"     # first bar (open time) an order may be filled in
    end_utc: str = "2027-01-28T21:45:00Z"       # open positions are closed at the close of the bar ending here
    balance: float = 1000.0
    target_usd: float = 100.0
    stop_usd: float = 200.0
    risk_pct: float = 3.0                       # as in the dashboard: over budget is allowed up to 2 x for one minimum lot
    max_lots: float = 0.3
    min_lot: float = 0.01
    oz_per_lot: float = 100.0
    leverage: float = 100.0
    news_before_min: int = 30
    news_after_min: int = 30
    fomc_after_min: int = 60
    note: str = ""
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "PaperPlan":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self) -> dict:
        return asdict(self)


def blackout_mask(index: pd.DatetimeIndex, events: list[dict], plan: PaperPlan) -> np.ndarray:
    """True where a bar CLOSES inside a news window (same windows as the dashboard's NewsMonitor).
    `events`: [{"time": ISO, "title": str}], high-impact US releases only."""
    mask = np.zeros(len(index), dtype=bool)
    closes = index + M15
    for ev in events or []:
        t0 = pd.Timestamp(ev["time"]).tz_convert("UTC")
        after = plan.fomc_after_min if NewsMonitor.is_fomc(ev.get("title", "")) else plan.news_after_min
        mask |= (closes >= t0 - pd.Timedelta(minutes=plan.news_before_min)) & (closes <= t0 + pd.Timedelta(minutes=after))
    return mask


def _timing_ok_next(index: pd.DatetimeIndex, p: S.StrategyParams) -> np.ndarray:
    """Is the bar AFTER each bar inside the allowed entry hours (engine.Engine._next_bar_timing_ok)?"""
    ny = (index + M15).tz_convert(NY)
    h = np.asarray((ny.hour + ny.minute / 60.0 + 0.25) % 24, float)
    dow = np.asarray(ny.dayofweek)
    ok = (dow <= 4) & ~((dow == 4) & (h > p.friday_cutoff_ny))
    if p.day_cutoff_ny is not None:
        ok &= ~((h >= p.day_cutoff_ny) & (h < 17.0))
    return ok


class Book:
    """Open and closed positions of the account, with the account target / stop applied bar by bar."""

    def __init__(self, m15: pd.DataFrame, plan: PaperPlan, sp: np.ndarray, sl: np.ndarray, clock: Clock):
        self.plan, self.sp, self.sl, self.clock = plan, sp, sl, clock
        self.h, self.l, self.o, self.c = (m15[k].to_numpy(float) for k in ("high", "low", "open", "close"))
        self.index = m15.index
        self.pos: list[dict] = []
        self.done: dict | None = None            # {"i": bar, "why": account_target | account_stop | period_end}
        self.scanned = -1

    # ---- money
    def realized(self, k: int) -> float:
        """Closed profit after bar k."""
        return sum(p["usd"] for p in self.pos if p["reason"] != "open" and p["exit_i"] <= k)

    def _swap(self, p: dict, k: int) -> float:
        rate = SWAP_LONG_PCT if p["dir"] > 0 else SWAP_SHORT_PCT
        return float(self.clock.session[k] - self.clock.session[p["entry_i"]]) * rate * p["entry"] * p["oz"]

    def value(self, p: dict, k: int, what: str) -> float:
        """Open profit of p in bar k: 'best' / 'worst' price of the bar, or its 'close'."""
        if p["dir"] > 0:
            px = {"best": self.h[k], "worst": self.l[k], "close": self.c[k]}[what]
            return (px - p["entry"]) * p["oz"] - self._swap(p, k)
        px = {"best": self.l[k], "worst": self.h[k], "close": self.c[k]}[what] + self.sp[k]
        return (p["entry"] - px) * p["oz"] - self._swap(p, k)

    def open_at(self, k: int) -> list[dict]:
        """Positions still open at the end of bar k."""
        return [p for p in self.pos if p["entry_i"] <= k and (p["reason"] == "open" or p["exit_i"] > k)]

    def equity(self, k: int) -> float:
        return self.plan.balance + self.realized(k) + sum(self.value(p, k, "close") for p in self.open_at(k))

    def price_for(self, pos: list[dict], k: int, usd: float) -> float:
        """The price (bid for longs, ask for shorts) at which `pos` together are worth `usd`."""
        d, oz = pos[0]["dir"], sum(p["oz"] for p in pos)
        base = sum(p["oz"] * p["entry"] for p in pos) / oz
        return base + d * (usd + sum(self._swap(p, k) for p in pos)) / oz

    def _flatten(self, k: int, px: float, why: str):
        for p in self.open_at(k):
            sw = self._swap(p, k)
            p.update(exit_i=k, exit=px, reason=why, usd=p["dir"] * (px - p["entry"]) * p["oz"] - sw,
                     nights=int(self.clock.session[k] - self.clock.session[p["entry_i"]]))
            p["R"] = p["usd"] / (p["risk"] * p["oz"])
        self.done = {"i": k, "why": why}

    def scan(self, upto: int, end_i: int | None):
        """Apply the account target, the account stop and the end of the period on bars <= upto."""
        k = self.scanned + 1
        while k <= upto and self.done is None:
            live = self.open_at(k)
            got = self.realized(k)
            if live:
                d = live[0]["dir"]
                if got + sum(self.value(p, k, "worst") for p in live) <= -self.plan.stop_usd:
                    lim = self.price_for(live, k, -self.plan.stop_usd - got)
                    opened = self.o[k] + (self.sp[k] if d < 0 else 0.0)
                    fresh = all(p["entry_i"] == k for p in live)
                    px = lim if fresh else (min(lim, opened) if d > 0 else max(lim, opened))    # gap through the level
                    self._flatten(k, px - d * self.sl[k], "account_stop")
                elif got + sum(self.value(p, k, "best") for p in live) >= self.plan.target_usd:
                    self._flatten(k, self.price_for(live, k, self.plan.target_usd - got), "account_target")
                elif end_i is not None and k >= end_i:
                    self._flatten(k, self.c[k] - self.sl[k] if d > 0 else self.c[k] + self.sp[k] + self.sl[k], "period_end")
            elif got >= self.plan.target_usd or got <= -self.plan.stop_usd:
                self.done = {"i": k, "why": "account_target" if got > 0 else "account_stop"}
            elif end_i is not None and k >= end_i:
                self.done = {"i": k, "why": "period_end"}
            self.scanned = k
            k += 1
        if self.done is not None:                # nothing opened later counts
            self.pos = [p for p in self.pos if p["entry_i"] <= self.done["i"]]


def replay(m15: pd.DataFrame, plan: PaperPlan, h1_hist: pd.DataFrame | None = None, events: list[dict] | None = None) -> dict:
    """The account from `plan.start_utc` to the last closed bar of `m15` (15-minute BID bars, UTC open times)."""
    inst = INSTRUMENTS[plan.symbol]
    r = mode_rules(inst, plan.mode, plan.day_mode)
    if not r.stop_entry:
        raise ValueError("the paper account trades the stop-order mode (積極模式)")
    p = r.params
    m15 = m15[["open", "high", "low", "close"] + (["volume"] if "volume" in m15 else [])].astype(float)
    n = len(m15)
    f = S.compute_features(m15, h1_hist, p)
    black = blackout_mask(m15.index, events or [], plan)
    t = S.rule_table(m15, f, p, black)
    px = m15["open"].to_numpy(float)
    sp, sl = px * inst.spread_pct, px * inst.slip_pct
    clock = Clock.build(m15.index)
    atr1 = f["h1_atr"].to_numpy(float)
    c = m15["close"].to_numpy(float)
    sig, fills = stop_entry_candidates(m15, f, t)
    start, end = pd.Timestamp(plan.start_utc), pd.Timestamp(plan.end_utc)
    s0 = int(m15.index.searchsorted(start))                       # first bar of the account
    after_end = np.flatnonzero(m15.index + M15 >= end)
    end_i = int(after_end[0]) if after_end.size else None

    # the order resting for the NEXT bar as decided at each close (level = the 18 h high / low including this bar)
    nb = int(p.breakout_hours * 4)
    hi_next = m15["high"].rolling(nb, min_periods=nb).max().to_numpy(float)
    lo_next = m15["low"].rolling(nb, min_periods=nb).min().to_numpy(float)
    inside_hi = c <= f["chan_hi"].to_numpy(float)
    inside_lo = c >= f["chan_lo"].to_numpy(float)
    sq = t["squeeze_ok"].to_numpy(bool)
    want = np.where(t["long_setup"].to_numpy(bool) & inside_hi & sq, 1, np.where(t["short_setup"].to_numpy(bool) & inside_lo & sq, -1, 0))
    want = np.where(_timing_ok_next(m15.index, p), want, 0)
    level = np.where(want > 0, hi_next, lo_next)
    stop_next = c - want * p.stop_atr_h1 * atr1

    book = Book(m15, plan, sp, sl, clock)
    book.scanned = s0 - 1
    sim_plan = p.plan(swap=True)
    skipped = []

    def lots_for(i: int, lvl: float, stp: float) -> dict:
        eq = plan.balance + book.realized(i)
        return size_position(eq, plan.risk_pct, abs(lvl - stp), c[i], plan.oz_per_lot, plan.min_lot, plan.max_lots, plan.leverage, sp[i])

    def room_at(i: int, d: int) -> str | None:
        """Why an order decided at the close of bar i may not rest (None = it may)."""
        past = [x for x in book.pos if x["entry_i"] <= i]          # the order log asks about earlier bars too: later trades must not count
        live = [x for x in past if x["reason"] == "open" or x["exit_i"] >= i + 1]
        if live:
            if r.max_open and len(live) >= r.max_open:
                return f"已有 {len(live)} 張單"
            if r.same_dir and any(x["dir"] != d for x in live):
                return "方向和持倉相反"
        elif r.cooldown_when_flat and past:
            last = max(x["exit_i"] for x in past)
            if i < last + p.cooldown_bars + 1:
                return "剛出場，冷卻 1 小時"
        return None

    for i in np.flatnonzero(sig):
        i = int(i)
        if i + 1 < s0 or i + 1 >= n or (end_i is not None and i + 1 > end_i):
            continue
        book.scan(i, end_i)
        if book.done is not None:
            break
        d = int(sig[i])
        if room_at(i, d) is not None:
            continue
        lvl = float(f["chan_hi"].iloc[i + 1] if d > 0 else f["chan_lo"].iloc[i + 1])
        stp = float(c[i] - d * p.stop_atr_h1 * atr1[i])
        sz = lots_for(i, lvl, stp)
        if sz["skip"]:
            skipped.append({"time": m15.index[i + 1], "dir": d, "level": lvl, "stop": stp, "risk_usd": sz.get("loss_per_unit")})
            continue
        dfi = m15.copy()
        dfi.iloc[i + 1, dfi.columns.get_loc("open")] = fills[i + 1]
        one = np.zeros(n, dtype=np.int64)
        one[i] = d
        tr = simulate_plan(dfi, one, atr1, sim_plan, sp, sl, clock)
        if tr.empty:
            continue
        x = tr.iloc[0]
        is_open = x["reason"] == "end"
        oz = sz["units"] * plan.min_lot * plan.oz_per_lot
        fl = f.iloc[i]
        book.pos.append({
            "id": 0, "dir": d, "lots": sz["lots"], "oz": oz, "sig_i": i, "entry_i": i + 1, "exit_i": n - 1 if is_open else int(x["exit_i"]),
            "level": lvl, "entry": float(x["entry"]), "init_stop": float(x["init_stop"]), "stop": float(x["stop_last"]), "risk": float(x["risk"]),
            "exit": None if is_open else float(x["exit"]), "reason": "open" if is_open else str(x["reason"]),
            "R": None if is_open else float(x["R"]), "usd": 0.0 if is_open else float(x["R"]) * float(x["risk"]) * oz, "nights": int(x["nights"]),
            "nth": len([q for q in book.pos if q["reason"] == "open" or q["exit_i"] >= i + 1]) + 1,
            "why": {"d1": int(fl["trend_d1"]), "h4": int(fl["trend_h4"]), "h1": int(fl["trend_h1"]), "adx": round(float(fl["h1_adx"]), 1),
                    "ext": round(float(d * fl["d1_ext"]), 2), "atr_h1": round(float(atr1[i]), 2),
                    "squeeze_pct": round(float(f["m15_bw_pct"].iloc[max(0, i - p.squeeze_bars):i].min()), 2),
                    "hour_ny": round(float(f["ny_close_h"].iloc[i]), 2)},
        })
        # an open or a later exit can still be cut short by the account rules: scan() rewrites it
    book.scan(n - 1, end_i)

    # best / worst open profit of each position while it was held (R); the exit bar counts only through the exit itself
    for q in book.pos:
        ks = range(q["entry_i"], q["exit_i"] + (1 if q["reason"] == "open" else 0))
        u, end_r = q["risk"] * q["oz"], [q["R"]] if q["R"] is not None else []
        q["mfe_R"] = max([book.value(q, k, "best") / u for k in ks] + end_r + [0.0])
        q["mae_R"] = min([book.value(q, k, "worst") / u for k in ks] + end_r + [0.0])
    for k, q in enumerate(book.pos, 1):
        q["id"] = k

    # the order log: what was resting after each close
    last_i = book.done["i"] if book.done else n - 1
    orders, cur = [], None
    for i in range(max(s0 - 1, 0), min(last_i, n - 1) + 1):
        filled = [q for q in book.pos if q["entry_i"] == i]
        if cur is not None and filled:
            orders.append({"time": m15.index[i] + M15, "event": "成交", "dir": cur["dir"], "level": filled[0]["level"], "stop": filled[0]["init_stop"],
                           "lots": filled[0]["lots"], "trade": filled[0]["id"], "why": ""})
            cur = None
        new, why = None, ""
        if book.done and i >= book.done["i"]:
            why = REASON[book.done["why"]]
        elif end_i is not None and i >= end_i:
            why = "期滿"
        elif want[i] != 0:
            why = room_at(i, int(want[i])) or ""
            if not why:
                sz = lots_for(i, float(level[i]), float(stop_next[i]))
                if sz["skip"]:
                    why = f"0.01 手停損要虧 ${sz.get('loss_per_unit', 0):.0f}，超過單筆上限"
                else:
                    new = {"dir": int(want[i]), "level": float(level[i]), "stop": float(stop_next[i]), "lots": sz["lots"], "risk_usd": sz["risk_usd"]}
        else:
            why = _why_not(t.iloc[i], f.iloc[i], bool(inside_hi[i]), bool(inside_lo[i]), p, bool(_timing_ok_next(m15.index[i:i + 1], p)[0]))
        a = atr1[i] if np.isfinite(atr1[i]) else 1.0
        when = m15.index[i] + M15
        if new and (cur is None or cur["dir"] != new["dir"]):
            orders.append({"time": when, "event": "掛單", **{k: new[k] for k in ("dir", "level", "stop", "lots")}, "trade": None, "why": ""})
            cur = new
        elif new and (abs(new["level"] - cur["level"]) >= 0.25 * a or abs(new["stop"] - cur["stop"]) >= 0.5 * a or new["lots"] != cur["lots"]):
            orders.append({"time": when, "event": "改單", **{k: new[k] for k in ("dir", "level", "stop", "lots")}, "trade": None, "why": ""})
            cur = new
        elif new is None and cur is not None:
            orders.append({"time": when, "event": "取消", "dir": cur["dir"], "level": cur["level"], "stop": cur["stop"], "lots": cur["lots"], "trade": None, "why": why})
            cur = None
        last_new, last_why = new, why

    # equity after every bar of the account
    eq_i = np.arange(s0, last_i + 1)
    equity = pd.Series([book.equity(int(k)) for k in eq_i], index=m15.index[eq_i] + M15, dtype=float)
    live = book.open_at(n - 1) if book.done is None else []
    for q in live:
        q["open_usd"] = book.value(q, n - 1, "close")
        q["open_R"] = q["open_usd"] / (q["risk"] * q["oz"])
    closed = sum(q["usd"] for q in book.pos if q["reason"] != "open")
    if last_new:                                  # where the account goal is reached once this order fills (with what is open now)
        oz = last_new["lots"] * plan.oz_per_lot
        now_i = n - 1
        both = [q for q in live] + [{"dir": last_new["dir"], "oz": oz, "entry": last_new["level"], "entry_i": now_i}]
        last_new = dict(last_new, target_price=book.price_for(both, now_i, plan.target_usd - book.realized(now_i)))
    fl, tl = f.iloc[-1], t.iloc[-1]
    state = {
        "asof": m15.index[-1] + M15, "price": float(c[-1]), "equity": float(equity.iloc[-1]) if len(equity) else plan.balance,
        "closed_usd": float(closed), "open_usd": float(sum(book.value(q, n - 1, "close") for q in live)),
        "done": None if book.done is None else {"why": book.done["why"], "time": m15.index[book.done["i"]] + M15},
        "order": last_new if len(eq_i) or s0 >= n - 1 else None, "no_order_why": last_why if (len(eq_i) or s0 >= n - 1) else "",
        "target_price": book.price_for(live, n - 1, plan.target_usd - book.realized(n - 1)) if live else None,
        "trend": {"d1": int(fl["trend_d1"]), "h4": int(fl["trend_h4"]), "h1": int(fl["trend_h1"])}, "adx": float(fl["h1_adx"]), "atr_h1": float(atr1[-1]),
        "ext": float(fl["d1_ext"]), "chan_hi": float(hi_next[-1]), "chan_lo": float(lo_next[-1]), "news_ok": bool(tl["news_ok"]),
    }
    return {"plan": plan, "trades": book.pos, "orders": orders, "equity": equity, "state": state, "skipped": skipped,
            "bars": m15.iloc[max(s0 - 1, 0):], "rules": t, "features": f, "want": want}


def _why_not(tl: pd.Series, fl: pd.Series, in_hi: bool, in_lo: bool, p: S.StrategyParams, timing_next: bool) -> str:
    """One plain-language reason why no order rests after this close."""
    d1 = int(fl["trend_d1"])
    if d1 == 0:
        return "日線沒有方向"
    side, word = ("long", "多") if d1 > 0 else ("short", "空")
    if not bool(tl[f"{side}_h4"]):
        return f"4 小時沒有跟日線同方向（偏{word}）"
    if not bool(tl[f"{side}_h1"]):
        return f"1 小時沒有跟日線同方向（偏{word}）"
    if not bool(tl["news_ok"]):
        return "重大數據公布前後"
    if not bool(tl["adx_ok"]):
        return f"1 小時 ADX {fl['h1_adx']:.0f}，已經走太急"
    if not bool(tl[f"{side}_ext"]):
        return "離日均線太遠"
    if not bool(tl["timing_ok"]) or not timing_next:
        return "不在可進場時段（美東 12:00 後）"
    if not bool(tl["squeeze_ok"]):
        return "波動還沒收斂"
    if not (in_hi if d1 > 0 else in_lo):
        return "收盤已經在通道外"
    return ""


def daily_log(res: dict) -> list[dict]:
    """One row per trading day (New York 17:00 to 17:00): price, hours an order was resting, what blocked it."""
    bars, f, t, want = res["bars"], res["features"], res["rules"], res["want"]
    if bars.empty:
        return []
    start = pd.Timestamp(res["plan"].start_utc)
    idx = f.index.get_indexer(bars.index)
    p = mode_rules(INSTRUMENTS[res["plan"].symbol], res["plan"].mode, res["plan"].day_mode).params
    c = bars["close"].to_numpy(float)
    chi, clo = f["chan_hi"].to_numpy(float)[idx], f["chan_lo"].to_numpy(float)[idx]
    ny_day = (bars.index.tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=7)).normalize()
    next_ok = _timing_ok_next(bars.index, p)
    rows = []
    for day in pd.unique(ny_day):
        m = np.flatnonzero((ny_day == day) & (bars.index >= start))
        if not m.size:
            continue
        reasons: dict[str, int] = {}
        for k in m:
            if want[idx[k]] == 0:
                w = _why_not(t.iloc[idx[k]], f.iloc[idx[k]], c[k] <= chi[k], c[k] >= clo[k], p, bool(next_ok[k])) or "—"
                w = "ADX 超過 30，走太急" if "ADX" in w else w.split("，")[0]
                reasons[w] = reasons.get(w, 0) + 1
        top = sorted(reasons.items(), key=lambda kv: -kv[1])[:2]
        b = bars.iloc[m]
        rows.append({"day": pd.Timestamp(day).date().isoformat(), "open": float(b["open"].iloc[0]), "high": float(b["high"].max()), "low": float(b["low"].min()),
                     "close": float(b["close"].iloc[-1]), "setup_h": round(float((want[idx[m]] != 0).sum()) / 4, 1), "hours": round(len(m) / 4, 1),
                     "blocked": [{"why": w, "h": round(v / 4, 1)} for w, v in top]})
    return rows
