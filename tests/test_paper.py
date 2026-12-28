"""模擬操盤 (goldsignal/paper.py): same trades as the live rules, no look-ahead, account target / stop, feed merging."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import paper_update as U  # noqa: E402
from goldsignal import strategy as S  # noqa: E402
from goldsignal.active import mode_rules, pending_order, run_mode  # noqa: E402
from goldsignal.instruments import INSTRUMENTS  # noqa: E402
from goldsignal.paper import PaperPlan, daily_log, replay  # noqa: E402
from goldsignal.paper_journal import write_journal  # noqa: E402

START = "2026-12-07T00:00:00Z"
END_OF_TEST = pd.Timestamp("2026-12-28T07:00:00Z")      # bars after this are still being added by the daily update


@pytest.fixture(scope="module")
def data():
    b = U.load_bars()
    b = b[(b.index < END_OF_TEST)][["open", "high", "low", "close"]].astype(float).assign(volume=0.0)
    w = pd.read_csv(ROOT / "paper" / "data" / "warmup_h1.csv.gz", index_col=0)
    w.index = pd.to_datetime(w.index, utc=True)
    return b, w.assign(volume=0.0)


FREE = PaperPlan(start_utc=START, end_utc="2030-01-01T00:00:00Z", balance=1e6, target_usd=1e12, stop_usd=1e12, risk_pct=0.1, max_lots=1e9)


def test_same_trades_as_the_live_rules(data):
    b, w = data
    res = replay(b, FREE, h1_hist=w)
    inst = INSTRUMENTS["XAUUSD"]
    r = mode_rules(inst, "active", True)
    f = S.compute_features(b, w, r.params)
    px = b["open"].to_numpy(float)
    tr = run_mode(b, f, r, px * inst.spread_pct, px * inst.slip_pct, swap=True)
    tr = tr[tr["entry_time"] >= pd.Timestamp(START)]
    assert len(tr) >= 5
    got = [(b.index[q["entry_i"]], q["dir"], round(q["R"], 6)) for q in res["trades"] if q["R"] is not None]
    want = [(x.entry_time, x.dir, round(x.R, 6)) for x in tr.itertuples() if x.reason != "end"]
    assert got == want


def test_order_now_matches_the_dashboard(data):
    b, w = data
    r = mode_rules(INSTRUMENTS["XAUUSD"], "active", True)
    seen = 0
    for cut in range(len(b) - 400, len(b), 37):
        x = b.iloc[:cut]
        f = S.compute_features(x, w, r.params)
        po = pending_order(x, f, S.rule_table(x, f, r.params), r.params)
        o = replay(x, replace(FREE, start_utc=(x.index[-1] + pd.Timedelta(minutes=15)).isoformat()), h1_hist=w)["state"]["order"]
        if o is not None:
            assert po is not None and o["dir"] == po["dir"] and o["level"] == pytest.approx(po["level"]) and o["stop"] == pytest.approx(po["stop"])
            seen += 1
    assert seen


def test_no_look_ahead(data):
    b, w = data
    plan = replace(FREE, balance=1000.0, target_usd=60.0, stop_usd=200.0, risk_pct=3.0, max_lots=0.3)
    full = replay(b, plan, h1_hist=w)
    for cut in (len(b) - 900, len(b) - 500, len(b) - 111):
        part = replay(b.iloc[:cut], plan, h1_hist=w)
        t = b.index[cut - 1] + pd.Timedelta(minutes=15)
        a = [(q["entry_i"], q["exit_i"], round(q["usd"], 6), q["reason"]) for q in part["trades"] if q["reason"] != "open"]
        z = [(q["entry_i"], q["exit_i"], round(q["usd"], 6), q["reason"]) for q in full["trades"] if q["reason"] != "open" and q["exit_i"] < cut]
        assert a == z
        pd.testing.assert_series_equal(part["equity"], full["equity"].loc[:t], check_freq=False)
        assert [(o["time"], o["event"], o["level"]) for o in part["orders"]] == [(o["time"], o["event"], o["level"]) for o in full["orders"] if o["time"] <= t]


def test_every_fill_had_an_order_resting(data):
    b, w = data
    res = replay(b, FREE, h1_hist=w)
    log, fills = res["orders"], [o for o in res["orders"] if o["event"] == "成交"]
    assert [o["trade"] for o in fills] == [q["id"] for q in res["trades"]] and len(fills) >= 5
    for o, q in zip(fills, res["trades"]):
        before = log[log.index(o) - 1]                       # the order as last placed or moved
        assert before["event"] in ("掛單", "改單") and before["dir"] == q["dir"] and before["time"] <= b.index[q["entry_i"]]
        assert abs(before["level"] - q["level"]) < 0.25 * 30 and abs(before["stop"] - q["init_stop"]) < 0.5 * 30


def test_account_target_and_stop(data):
    b, w = data
    base = replace(FREE, balance=1000.0, risk_pct=3.0, max_lots=0.3)
    hit = replay(b, replace(base, target_usd=5.0, stop_usd=500.0), h1_hist=w)
    assert hit["state"]["done"]["why"] == "account_target"
    assert hit["state"]["closed_usd"] == pytest.approx(5.0, abs=1e-6)
    assert hit["state"]["order"] is None and not [q for q in hit["trades"] if q["reason"] == "open"]
    lost = replay(b, replace(base, target_usd=500.0, stop_usd=30.0), h1_hist=w)
    assert lost["state"]["done"]["why"] == "account_stop"
    assert -34.0 < lost["state"]["closed_usd"] <= -30.0


def test_news_window_cancels_the_order(data):
    b, w = data
    res = replay(b, FREE, h1_hist=w)
    i = next(k for k in range(len(b) - 1, 0, -1) if res["want"][k] != 0)
    ev = [{"time": (b.index[i] + pd.Timedelta(minutes=30)).isoformat(), "title": "Non-Farm Payrolls"}]
    assert replay(b, FREE, h1_hist=w, events=ev)["want"][i] == 0


def test_merge_keeps_final_bars():
    ix = pd.date_range("2026-12-28", periods=6, freq="15min", tz="UTC")
    mk = lambda v, src, i: pd.DataFrame({"open": v, "high": v, "low": v, "close": v, "src": src}, index=ix[i])
    stored = pd.concat([mk(10.0, "D", slice(0, 2)), mk(11.0, "H", slice(2, 4))])
    out, _ = U.merge_bars(stored, mk(20.0, "D", slice(0, 3)), mk(20.5, "H", slice(0, 6)), ix[5])
    assert list(out["open"]) == [10.0, 10.0, 20.0, 20.5, 20.5, 20.5]
    assert list(out["src"]) == ["D", "D", "D", "H", "H", "H"]
    # feeds that disagree: only the main one is used; no new download: the last provisional bars stay
    out, notes = U.merge_bars(stored, mk(20.0, "D", slice(0, 3)), mk(30.0, "H", slice(0, 6)), ix[5])
    assert notes and list(out["open"]) == [10.0, 10.0, 20.0, 11.0]
    # the main feed stops: the second one takes over and becomes final after 36 hours
    late = U.merge_bars(stored, stored.iloc[0:0], mk(11.5, "H", slice(0, 6)), ix[5] + pd.Timedelta(hours=40))[0]
    assert list(late["src"]) == ["D", "D", "h_final", "h_final", "h_final", "h_final"]


def test_journal_files(data, tmp_path):
    b, w = data
    (tmp_path / "review.json").write_text(json.dumps({"trades": {"1": "測試筆記"}}), encoding="utf-8")
    res = replay(b, replace(FREE, balance=1000.0, risk_pct=3.0, max_lots=0.3, target_usd=100.0, stop_usd=200.0), h1_hist=w)
    s = write_journal(res, tmp_path / "journal", tmp_path)
    assert {p.name for p in (tmp_path / "journal").iterdir()} == {"state.json", "equity.svg", "trades.csv", "orders.csv", "daily.csv", "README.md"}
    assert "測試筆記" in (tmp_path / "journal" / "README.md").read_text(encoding="utf-8")
    assert s["equity"] == pytest.approx(1000 + s["closed_usd"] + s["open_usd"], abs=0.02)
    assert sum(t["usd"] for t in s["trades"] if t["usd"] is not None) == pytest.approx(s["closed_usd"], abs=0.05)
    assert daily_log(res)
