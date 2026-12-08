import collections

import numpy as np
import pandas as pd
import pytest

from kaelisbot import adaptive as ad
from kaelisbot.backtest import prepare_all, run_portfolio, validate
from kaelisbot.config import RiskCfg, config_from_dict
from kaelisbot.engine import Engine
from kaelisbot.exchange import PaperExchange
from kaelisbot.store import Store
from kaelisbot.strategy import MeanReversionStrategy, TrendStrategy
from tests.conftest import FakeClient, make_trend
from tests.test_engine import Quiet


def ranging(n=2500, seed=3, phi=0.85, sig=0.012):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, sig)
    c = 100 * np.exp(x); o = np.concatenate([[100], c[:-1]])
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.003, n))); l = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.003, n)))
    return pd.DataFrame({"ts": (np.arange(n) * 3600_000 + 1_600_000_000_000).astype("int64"),
                         "open": o, "high": h, "low": l, "close": c, "volume": 1.0})


def test_meanrev_vectorized_matches_row_rule():
    cfg = config_from_dict({"enabled_strategies": ["meanrev"]})
    ms = MeanReversionStrategy(cfg.meanrev)
    d = ms.prepare(ranging())
    mask = ms.entry_mask(d).to_numpy()
    live = np.array([ms.entry(d.iloc[i]) is not None for i in range(len(d))])
    assert (mask == live).all() and mask.sum() > 5


def test_regimes_do_not_fight_each_other():
    """Em nenhum candle as duas estratégias disparam juntas (breakout vs queda esticada)."""
    cfg = config_from_dict({"enabled_strategies": ["trend", "meanrev"]})
    for df in (ranging(), make_trend(2500, seed=8, drift=0.001, vol=0.008)):
        t, m = TrendStrategy(cfg.strategy), MeanReversionStrategy(cfg.meanrev)
        both = t.entry_mask(t.prepare(df)).to_numpy() & m.entry_mask(m.prepare(df)).to_numpy()
        assert not both.any()


def test_meanrev_backtest_exits_by_target_time_or_stop():
    cfg = config_from_dict({"enabled_strategies": ["meanrev"]})
    res = run_portfolio(prepare_all({"X/USDT": ranging()}, cfg), cfg, 1000)
    assert res.summary(1000)["trades"] >= 5
    assert {t["reason"] for t in res.trades} <= {"target", "time", "stop"}
    assert {t["strat"] for t in res.trades} == {"meanrev"}
    assert all(t["i_out"] > t["i_in"] for t in res.trades)


def test_combined_runs_both_and_tags_trades():
    cfg = config_from_dict({"enabled_strategies": ["trend", "meanrev"], "strategy": {"adx_min": 22}})
    up = make_trend(1500, seed=21, drift=0.003, vol=0.004)
    rng = ranging(1500, seed=5)
    rng["ts"] = up["ts"].iloc[-1] + 3600_000 * np.arange(1, 1501)
    rng[["open", "high", "low", "close"]] *= float(up["close"].iloc[-1]) / 100
    df = pd.concat([up, rng], ignore_index=True)
    res = run_portfolio(prepare_all({"X/USDT": df}, cfg), cfg, 1000)
    by = collections.Counter(t["strat"] for t in res.trades)
    assert by["trend"] > 0 and by["meanrev"] > 0


def test_validate_one_strategy_alone():
    cfg = config_from_dict({"enabled_strategies": ["trend", "meanrev"]})
    v = validate({"X/USDT": ranging()}, cfg, 1000, walk=False, strategy="meanrev")
    assert v["summary"]["trades"] >= 5 and isinstance(v["aprovado"], bool)


def test_strategy_weight_floor_and_newcomer():
    r = RiskCfg()
    assert ad.strategy_weight("trend", [], r) == 1.0
    assert ad.strategy_weight("meanrev", [], r) == r.new_strategy_weight          # recém-chegada
    assert ad.strategy_weight("meanrev", [1.0] * 12, r) == 1.0
    assert ad.strategy_weight("meanrev", [-1.0] * 12, r) == r.weight_floor        # desempenho ruim -> piso
    assert ad.strategy_weight("meanrev", [-1.0] * 12, r) <= 1.0


def test_engine_trades_meanrev_end_to_end(tmp_path):
    cfg = config_from_dict({"data_dir": str(tmp_path), "enabled_strategies": ["meanrev"],
                            "exchanges": {"binance": {"capital": 1000, "symbols": ["BTC/USDT"]}},
                            "risk": {"cooldown_minutes": 1, "vol_spike_ratio": 0}})
    df = ranging(900)
    store = Store(cfg.data_path / "t.sqlite")
    client = FakeClient(df)
    eng = Engine("binance", cfg, PaperExchange("binance", cfg.exchanges["binance"], cfg.costs, store, client), store, Quiet())
    seen_pos, last = False, None
    for cut in range(300, len(df) - 1):
        client.df = df.iloc[:cut + 1]
        store.delete("last_candle:BTC/USDT")
        eng.tick(float(client.df["ts"].iloc[-1]) / 1000 + 3605)
        pos = store.positions().get("BTC/USDT")
        if pos:
            seen_pos = True
            assert pos.strategy == "meanrev" and pos.stop_order_id
            assert pos.stop == pytest.approx(pos.stop)      # stop fixo: não sobe
            last = pos.stop if last is None else last
            assert pos.stop == pytest.approx(last)
        else:
            last = None
    assert seen_pos
    sells = [t for t in store.trades(100) if t[2] == "sell"]
    assert sells and {t[7] for t in sells} <= {"target", "time", "native_stop", "stop", "stop_backstop"}
    assert store.recent_pnls(50, "meanrev") and not store.recent_pnls(50, "trend")
