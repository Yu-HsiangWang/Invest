"""Writes the trading journal of the paper account (goldsignal/paper.py) in forms people can review:

  trades.csv    one row per position, with why it was opened, how it was closed, best / worst open profit, notes
  orders.csv    every order placed, moved, cancelled or filled, with the reason
  daily.csv     one row per trading day: what the market did, how long the setup was there, what blocked it
  equity.svg    the account against its target and its stop
  state.json    everything above for a web page
  README.md     the same for reading on GitHub

Review notes live in paper/review.json ({"trades": {"1": "..."}, "days": {"2026-12-28": "..."}, "lessons": [...]})
and are merged in; the files here are regenerated from scratch on every run.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paper import REASON, daily_log

WORD = {1: "做多", -1: "做空"}


def _iso(ts) -> str | None:
    return None if ts is None else pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ")


def _t(ts) -> str:
    return "" if ts is None else pd.Timestamp(ts).tz_convert("UTC").strftime("%m/%d %H:%M")


def _money(x: float, plus: bool = True) -> str:
    s = "-" if x < -0.004 else ("+" if plus and x > 0.004 else "")
    return f"{s}${abs(x):,.2f}"


def _review(folder: Path) -> dict:
    p = folder / "review.json"
    r = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {"trades": r.get("trades", {}), "days": r.get("days", {}), "lessons": r.get("lessons", [])}


def trade_rows(res: dict, notes: dict) -> list[dict]:
    plan, idx = res["plan"], res["features"].index
    q15, rows, eq = pd.Timedelta(minutes=15), [], plan.balance
    last = len(idx) - 1
    for q in sorted(res["trades"], key=lambda x: (x["exit_i"], x["id"])):
        is_open = q["reason"] == "open"
        if not is_open:
            eq += q["usd"]
        q["_eq"] = None if is_open else eq
    for q in res["trades"]:
        is_open = q["reason"] == "open"
        w = q["why"]
        up = "漲" if q["dir"] > 0 else "跌"
        why = (f"日線、4 小時、1 小時都偏{up}；ADX {w['adx']:.0f}（≤ 30）；離日均線 {w['ext']:.1f} 個日 ATR（≤ 1.5）；"
               f"突破前波動收斂到近 200 根的 {w['squeeze_pct'] * 100:.0f}%；碰到 18 小時{'高' if q['dir'] > 0 else '低'}點 {q['level']:,.2f} 成交"
               + (f"（第 {q['nth']} 張）" if q["nth"] > 1 else ""))
        rows.append({
            "id": q["id"], "dir": q["dir"], "lots": q["lots"], "entry_time": _iso(idx[q["entry_i"]]), "entry": round(q["entry"], 2),
            "init_stop": round(q["init_stop"], 2), "risk_usd": round(q["risk"] * q["oz"], 2),
            "exit_time": None if is_open else _iso(idx[q["exit_i"]] + q15), "exit": None if is_open else round(q["exit"], 2),
            "reason": REASON.get(q["reason"], q["reason"]), "usd": None if is_open else round(q["usd"], 2), "R": None if is_open else round(q["R"], 2),
            "open_usd": round(q["open_usd"], 2) if is_open else None, "open_R": round(q["open_R"], 2) if is_open else None,
            "mfe_R": round(q["mfe_R"], 2), "mae_R": round(q["mae_R"], 2),
            "hours": round(((last if is_open else q["exit_i"]) - q["entry_i"] + 1) / 4, 1), "nights": q["nights"],
            "stop_now": round(q["stop"], 2) if is_open else None, "equity_after": None if q["_eq"] is None else round(q["_eq"], 2),
            "why": why, "note": notes["trades"].get(str(q["id"]), ""),
        })
    return rows


def equity_points(eq: pd.Series, start: str, balance: float) -> list[list]:
    """[[ISO time, equity]]: the start, every hour's last value and the latest one."""
    pts = [[_iso(start), round(balance, 2)]]
    if len(eq):
        h = eq.groupby(eq.index.floor("h")).last()
        x = eq[eq.index.isin(eq.groupby(eq.index.floor("h")).tail(1).index)] if len(h) else eq
        pts += [[_iso(t), round(float(v), 2)] for t, v in x.items()]
    return pts


def svg(points: list[list], plan) -> str:
    """A small line chart that reads on GitHub's light and dark backgrounds."""
    W, H, L, R, T, B = 860, 300, 58, 96, 18, 30
    t0, t1 = pd.Timestamp(plan.start_utc), pd.Timestamp(plan.end_utc)
    hi, lo = plan.balance + plan.target_usd, plan.balance - plan.stop_usd
    v = [p[1] for p in points]
    top, bot = max([hi] + v) + 15, min([lo] + v) - 15
    X = lambda t: L + (W - L - R) * float(np.clip((pd.Timestamp(t) - t0) / (t1 - t0), 0, 1))
    Y = lambda y: T + (H - T - B) * (top - y) / (top - bot)
    line = []
    for k, (t, y) in enumerate(points):
        line.append(f"{'M' if k == 0 else 'L'}{X(t):.1f},{Y(y):.1f}")
    lab = 'font-family="system-ui,sans-serif" font-size="12"'
    g = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="模擬帳戶淨值 {v[-1]:,.2f} 美元，目標 {hi:,.0f}，停損線 {lo:,.0f}">']
    for y, col, name in ((hi, "#2f9e6e", f"目標 ${hi:,.0f}"), (plan.balance, "#8a8f98", f"起點 ${plan.balance:,.0f}"), (lo, "#d1495b", f"停損 ${lo:,.0f}")):
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(y):.1f}" y2="{Y(y):.1f}" stroke="{col}" stroke-width="1" stroke-dasharray="5 5"/>')
        g.append(f'<text x="{W - R + 8}" y="{Y(y) + 4:.1f}" fill="{col}" {lab}>{name}</text>')
    for k in range(5):
        d = t0 + (t1 - t0) * k / 4
        g.append(f'<text x="{X(d):.1f}" y="{H - 8}" fill="#8a8f98" text-anchor="{"start" if k == 0 else "end" if k == 4 else "middle"}" {lab}>{d:%m/%d}</text>')
    g.append(f'<path d="{" ".join(line)}" fill="none" stroke="#c08a1e" stroke-width="2.5" stroke-linejoin="round"/>')
    g.append(f'<circle cx="{X(points[-1][0]):.1f}" cy="{Y(v[-1]):.1f}" r="4" fill="#c08a1e"/></svg>')
    return "\n".join(g) + "\n"


def headline(res: dict, rows: list[dict]) -> str:
    s, plan = res["state"], res["plan"]
    n = sum(r["reason"] != "持倉中" for r in rows)
    pl = s["equity"] - plan.balance
    txt = f"淨值 ${s['equity']:,.2f}（{_money(pl)}），已平倉 {n} 筆"
    if s["done"]:
        return txt + f"；{REASON[s['done']['why']]}，本輪結束"
    live = [r for r in rows if r["reason"] == "持倉中"]
    if live:
        txt += "；持倉 " + "、".join(f"{WORD[r['dir']]} {r['lots']:.2f} 手 @ {r['entry']:,.2f}（停損 {r['stop_now']:,.2f}）" for r in live)
    o = s["order"]
    if o:
        txt += f"；掛單 {'買進' if o['dir'] > 0 else '賣出'}停損單 {o['level']:,.2f}、停損 {o['stop']:,.2f}、{o['lots']:.2f} 手"
    elif not live:
        txt += f"；空手（{s['no_order_why'] or '等條件'}）"
    return txt


def _csv(path: Path, rows: list[dict], cols: list[tuple[str, str]]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:     # BOM: Excel then reads the Chinese correctly
        w = csv.writer(fh)
        w.writerow([c[1] for c in cols])
        for r in rows:
            w.writerow(["" if r.get(c[0]) is None else r.get(c[0]) for c in cols])


def write_journal(res: dict, out: Path, folder: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    plan, st, notes = res["plan"], res["state"], _review(folder)
    rows = trade_rows(res, notes)
    orders = [dict(o, n=k, time=_iso(o["time"]), level=round(o["level"], 2), stop=round(o["stop"], 2)) for k, o in enumerate(res["orders"], 1)]
    days = [dict(d, note=notes["days"].get(d["day"], "")) for d in daily_log(res)]
    pts = equity_points(res["equity"], plan.start_utc, plan.balance)
    closed = [r for r in rows if r["reason"] != "持倉中"]
    wins = [r for r in closed if r["usd"] > 0]
    head = headline(res, rows)
    stats = {"closed": len(closed), "wins": len(wins), "sum_R": round(sum(r["R"] for r in closed), 2), "fees_note": "點差 0.012%、滑價 0.005%、隔夜費已扣",
             "best_usd": max((r["usd"] for r in closed), default=None), "worst_usd": min((r["usd"] for r in closed), default=None),
             "low_equity": round(min([plan.balance] + [p[1] for p in pts]), 2)}
    order = None if st["order"] is None else {k: (round(v, 2) if isinstance(v, float) else v) for k, v in st["order"].items()}
    summary = {
        "headline": head, "equity": round(st["equity"], 2), "pnl": round(st["equity"] - plan.balance, 2), "start_balance": plan.balance,
        "target_equity": plan.balance + plan.target_usd, "stop_equity": plan.balance - plan.stop_usd,
        "to_target": round(max(plan.balance + plan.target_usd - st["equity"], 0.0), 2), "closed_n": len(closed), "wins": len(wins),
        "sum_R": stats["sum_R"], "open_n": len(rows) - len(closed), "price": round(st["price"], 2), "asof": _iso(st["asof"]),
        "start": _iso(plan.start_utc), "end": _iso(plan.end_utc), "low_equity": stats["low_equity"], "done": None if st["done"] is None else REASON[st["done"]["why"]],
        "waiting_for": st["no_order_why"], "provisional": st.get("provisional", 0),
        "days_left": max(0, int(np.ceil((pd.Timestamp(plan.end_utc) - pd.Timestamp(st.get("run_at") or st["asof"])) / pd.Timedelta(days=1)))),
    }
    now_rows = [{"kind": "持倉", "what": f"{WORD[r['dir']]} {r['lots']:.2f} 手", "dir": r["dir"], "lots": r["lots"], "price": r["entry"], "stop": r["stop_now"],
                 "target_price": None if st["target_price"] is None else round(st["target_price"], 2), "risk_usd": r["risk_usd"], "since": r["entry_time"],
                 "at_stop_usd": round(r["dir"] * (r["stop_now"] - r["entry"]) * r["lots"] * plan.oz_per_lot, 2), "usd": r["open_usd"], "R": r["open_R"], "trade": r["id"]} for r in rows if r["reason"] == "持倉中"]
    if order:
        now_rows.append({"kind": "掛單", "what": f"{'買進' if order['dir'] > 0 else '賣出'}停損單 {order['lots']:.2f} 手", "dir": order["dir"], "lots": order["lots"],
                         "price": order["level"], "stop": order["stop"], "target_price": order.get("target_price"), "risk_usd": order["risk_usd"], "since": _iso(st["asof"]),
                         "at_stop_usd": -order["risk_usd"], "usd": None, "R": None, "trade": None})
    now_rows = [dict(r, n=k) for k, r in enumerate(now_rows, 1)]
    od = (plan.extra or {}).get("odds", {})
    odds = [{"who": w, "hit": round(100 * od[a]), "mid": round(100 * (1 - od[a] - od[b])), "lose": round(100 * od[b])}
            for w, a, b in (("2017–2026 年", "hit", "lose"), ("只看 2026 年", "recent_hit", "recent_lose")) if a in od]
    state = {
        "summary": summary, "now": now_rows, "odds": odds,
        "headline": head, "asof": _iso(st["asof"]), "run_at": _iso(st.get("run_at") or st["asof"]), "price": round(st["price"], 2),
        "equity": round(st["equity"], 2), "closed_usd": round(st["closed_usd"], 2), "open_usd": round(st["open_usd"], 2),
        "done": None if st["done"] is None else {"why": REASON[st["done"]["why"]], "time": _iso(st["done"]["time"])},
        "order": order, "no_order_why": st["no_order_why"], "target_price": None if st["target_price"] is None else round(st["target_price"], 2),
        "trend": st["trend"], "adx": round(st["adx"], 1), "atr_h1": round(st["atr_h1"], 2), "ext": round(st["ext"], 2),
        "chan_hi": round(st["chan_hi"], 2), "chan_lo": round(st["chan_lo"], 2), "provisional": st.get("provisional", 0), "data_age_h": st.get("data_age_h"),
        "notes": st.get("notes", []), "plan": plan.to_dict(), "stats": stats, "trades": rows, "orders": orders, "days": days, "equity_curve": pts,
        "lessons": notes["lessons"], "events": [e for e in st.get("events", []) if pd.Timestamp(e["time"]) >= pd.Timestamp(plan.start_utc)],
        "skipped": [dict(x, time=_iso(x["time"])) for x in res["skipped"]],
    }
    body = ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in state.items())      # one line per part: small, and git diffs stay readable
    (out / "state.json").write_text("{\n" + body + "\n}\n", encoding="utf-8")
    (out / "equity.svg").write_text(svg(pts, plan), encoding="utf-8")
    _csv(out / "trades.csv", [dict(r, dir=WORD[r["dir"]]) for r in rows],
         [("id", "編號"), ("dir", "方向"), ("lots", "手數"), ("entry_time", "進場時間 UTC"), ("entry", "進場價"), ("init_stop", "初始停損"), ("risk_usd", "停損要虧 $"),
          ("exit_time", "出場時間 UTC"), ("exit", "出場價"), ("reason", "出場原因"), ("usd", "損益 $"), ("R", "損益 R"), ("mfe_R", "最大浮盈 R"), ("mae_R", "最大浮虧 R"),
          ("hours", "持有小時"), ("nights", "過夜數"), ("equity_after", "平倉後淨值 $"), ("why", "進場理由"), ("note", "復盤筆記")])
    _csv(out / "orders.csv", [dict(o, dir="買進停損單" if o["dir"] > 0 else "賣出停損單") for o in orders],
         [("time", "時間 UTC"), ("event", "動作"), ("dir", "單別"), ("level", "掛單價"), ("stop", "停損"), ("lots", "手數"), ("trade", "對應交易"), ("why", "原因")])
    _csv(out / "daily.csv", [dict(d, blocked="；".join(f"{b['why']}（{b['h']} 小時）" for b in d["blocked"])) for d in days],
         [("day", "交易日（美東 17:00 換日）"), ("open", "開"), ("high", "高"), ("low", "低"), ("close", "收"), ("setup_h", "條件到齊小時"), ("hours", "已開盤小時"),
          ("blocked", "沒掛單的主因"), ("note", "當天筆記")])
    (out / "README.md").write_text(_readme(state, plan), encoding="utf-8")
    return state


def _readme(s: dict, plan) -> str:
    L = ["# 模擬操盤日誌", "",
         f"> **這是模擬帳戶，沒有真的下單。** 本金 ${plan.balance:,.0f}，從 {_t(plan.start_utc)} 到 {_t(plan.end_utc)}（UTC），目標 +${plan.target_usd:,.0f}，虧到 −${plan.stop_usd:,.0f} 就停。"
         "規則在開始前就固定，見 [plan.json](../plan.json)；程式每次用真實報價重播。最後幾小時先用第二個來源的暫定報價，等 Dukascopy 的正式報價到了就換掉；正式報價存下來之後不再改。", "",
         f"**{s['headline']}**", "", f"更新到 {_t(s['asof'])} UTC，金價 {s['price']:,.2f}"
         + (f"；最後 {s['provisional']} 根 15 分 K 是暫定報價" if s["provisional"] else ""), "", "![淨值](equity.svg)", ""]
    for n in s["notes"]:
        L += [f"⚠ {n}", ""]
    L += ["## 每一筆交易", ""]
    if s["trades"]:
        L += ["| # | 方向 | 手數 | 進場（UTC） | 進場價 | 停損 | 風險 | 出場（UTC） | 出場價 | 原因 | 損益 | R | 最大浮盈 | 淨值 |", "|--:|---|--:|---|--:|--:|--:|---|--:|---|--:|--:|--:|--:|"]
        for r in s["trades"]:
            o = r["reason"] == "持倉中"
            L.append(f"| {r['id']} | {WORD[r['dir']]} | {r['lots']:.2f} | {_t(r['entry_time'])} | {r['entry']:,.2f} | {(r['stop_now'] if o else r['init_stop']):,.2f} | ${r['risk_usd']:.0f} | "
                     + ("— | — | 持倉中 | — | — | " if o else f"{_t(r['exit_time'])} | {r['exit']:,.2f} | {r['reason']} | {_money(r['usd'])} | {r['R']:+.2f} | ")
                     + f"{r['mfe_R']:+.2f}R | " + ("—" if o else f"${r['equity_after']:,.2f}") + " |")
        L += ["", "### 進場理由與復盤", ""]
        for r in s["trades"]:
            L.append(f"- **#{r['id']} {WORD[r['dir']]}**：{r['why']}。" + (f" **復盤**：{r['note']}" if r["note"] else ""))
    else:
        L.append("還沒有成交。")
    L += ["", "## 掛單紀錄（最近 25 筆）", ""]
    if s["orders"]:
        L += ["| 時間（UTC） | 動作 | 單別 | 掛單價 | 停損 | 手數 | 說明 |", "|---|---|---|--:|--:|--:|---|"]
        for o in s["orders"][-25:][::-1]:
            L.append(f"| {_t(o['time'])} | {o['event']} | {'買進' if o['dir'] > 0 else '賣出'}停損單 | {o['level']:,.2f} | {o['stop']:,.2f} | {o['lots']:.2f} | "
                     + (f"成為第 {o['trade']} 筆" if o["trade"] else o["why"]) + " |")
    else:
        L.append("還沒有掛單。")
    L += ["", "## 每天做了什麼", "", "| 交易日 | 收盤 | 高／低 | 條件到齊 | 沒掛單的主因 | 筆記 |", "|---|--:|---|--:|---|---|"]
    for d in s["days"][::-1]:
        L.append(f"| {d['day']} | {d['close']:,.2f} | {d['high']:,.2f}／{d['low']:,.2f} | {d['setup_h']}／{d['hours']} 小時 | "
                 + ("；".join(f"{b['why']}（{b['h']} 小時）" for b in d["blocked"]) or "—") + f" | {d['note']} |")
    if s["lessons"]:
        L += ["", "## 復盤心得", ""] + [f"- {x}" for x in s["lessons"]]
    odds = (plan.extra or {}).get("odds", {})
    L += ["", "## 規則", "",
          f"- 只做黃金，積極模式（和儀表板相同）：日線、4 小時、1 小時同方向，波動先收斂，在 18 小時高／低點掛停損單進場；停損 2×ATR(1h)、移動停損 5×ATR(1h)；美東 12:00 後不開新倉，16:45 沒賺到 0.25R 就平。",
          f"- 每筆風險 {plan.risk_pct:g}%（0.01 手超過預算但在 2 倍內仍做 0.01 手，再多就跳過），同方向最多 2 張。",
          f"- 已平倉＋浮盈一到 +${plan.target_usd:,.0f} 就全部平倉收工；虧到 −${plan.stop_usd:,.0f} 也停。",
          "- 美國重大數據前後 30 分鐘（FOMC 後 60 分鐘）不掛單。", "- 這個月內不改規則；要改，先過 15 年回測再說，不看幾筆輸贏。"]
    if odds:
        L.append(f"- 歷史上從任何一天開始照這套規則做一個月（{odds.get('window', '')}）：**{odds.get('hit', 0):.0%} 會先賺到 +${plan.target_usd:,.0f}**，{odds.get('lose', 0):.0%} 賠錢收場，"
                 f"{odds.get('l10', 0):.0%} 賠超過 $100，{odds.get('l20', 0):.0%} 賠到 $200。"
                 + (f"{odds['recent_window']}是 {odds['recent_hit']:.0%} 達標、{odds['recent_lose']:.0%} 賠錢。" if odds.get("recent_window") else ""))
    L += ["", "## 檔案", "", "- [trades.csv](trades.csv) 每筆交易、[orders.csv](orders.csv) 每次掛單、[daily.csv](daily.csv) 每日紀錄（可用 Excel 開）", "- 報價：`paper/data/bars_15m.csv`；重算：`python scripts/paper_update.py`", ""]
    return "\n".join(L)
