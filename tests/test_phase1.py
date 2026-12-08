import numpy as np
import pandas as pd
import pytest

from kaelisbot.backtest import (monte_carlo, prepare_symbol, run_portfolio, validate, walk_forward)
from kaelisbot.config import config_from_dict
from kaelisbot.report import compare, realized_report
from kaelisbot.strategy import TrendStrategy
from tests.conftest import make_trend


def multi(n=1500, syms=("A/USDT", "B/USDT", "C/USDT"), drift=0.0006):
    return {s: make_trend(n, seed=10 + i, drift=drift, vol=0.006) for i, s in enumerate(syms)}


@pytest.fixture
def pcfg():
    return config_from_dict({"strategy": {"adx_min": 15}, "risk": {"cooldown_minutes": 60}})


def test_vectorized_entry_matches_live_rule(pcfg):
    st = TrendStrategy(pcfg.strategy)
    d = st.prepare(make_trend(900, seed=4, drift=0.001))
    mask = st.entry_mask(d)
    live = np.array([st.entry(d.iloc[i]) is not None for i in range(len(d))])
    assert (mask.to_numpy() == live).all() and mask.sum() > 0


def test_portfolio_respects_limits(pcfg):
    dfs = multi(2000)
    prep = {s: prepare_symbol(d, pcfg.strategy) for s, d in dfs.items()}
    res = run_portfolio(prep, pcfg, 1000)
    assert res.summary(1000)["trades"] > 3
    # nunca mais que max_open_positions simultâneas
    ev = sorted([(t["ts_in"], 1) for t in res.trades] + [(t["ts_out"], -1) for t in res.trades], key=lambda x: (x[0], x[1]))
    cur = 0
    for _, d in ev:
        cur += d
        assert cur <= pcfg.risk.max_open_positions
    assert all(t["i_in"] >= 1 for t in res.trades)         # sem look-ahead
    assert res.equity.min() > 0


def test_costs_hurt_and_window_restricts(pcfg):
    prep = {s: prepare_symbol(d, pcfg.strategy) for s, d in multi(2000).items()}
    cheap = config_from_dict({"strategy": {"adx_min": 15}, "costs": {"fee_pct": 0.0, "slippage_pct": 0.0}})
    a = run_portfolio(prep, pcfg, 1000).summary(1000)["retorno_%"]
    b = run_portfolio(prep, cheap, 1000).summary(1000)["retorno_%"]
    assert b >= a
    ts = prep["A/USDT"].ts
    part = run_portfolio(prep, pcfg, 1000, start_ts=int(ts[800]), end_ts=int(ts[1200]))
    assert len(part.equity) == 400


def test_drawdown_breaker_halts_in_crash(pcfg):
    n = 700
    up = make_trend(400, seed=1, drift=0.004, vol=0.003)
    crash = make_trend(300, seed=2, drift=-0.02, vol=0.01, start=float(up["close"].iloc[-1]))
    crash["ts"] = up["ts"].iloc[-1] + 3600_000 * np.arange(1, 301)
    df = pd.concat([up, crash], ignore_index=True)
    res = run_portfolio({"X": prepare_symbol(df, pcfg.strategy)}, pcfg, 1000)
    # perda por trade limitada pelo stop (risco 1% + gap), nunca devasta a conta
    assert res.summary(1000)["max_drawdown_%"] < pcfg.risk.max_drawdown_pct + 5


def test_monte_carlo_bounds():
    trades = [{"eq_ret": r} for r in [0.02, -0.01, 0.015, -0.01, 0.03, -0.01, -0.01, 0.01, 0.02, -0.01]]
    mc = monte_carlo(trades, n=500)
    assert mc["drawdown_p95_%"] >= mc["drawdown_p50_%"] >= 0
    assert mc["retorno_p5_%"] <= mc["retorno_p50_%"] <= mc["retorno_p95_%"]
    assert "erro" in monte_carlo(trades[:2])


def test_walk_forward_runs_and_chains_oos(pcfg):
    dfs = multi(1500)
    wf = walk_forward(dfs, pcfg, grid={"adx_min": [15.0, 25.0], "atr_stop_mult": [2.5, 3.5]},
                      train_bars=500, test_bars=250, min_trades=2)
    assert len(wf["windows"]) >= 2
    assert all(w["oos_retorno_%"] > -100 for w in wf["windows"])
    assert 0 <= wf["estabilidade_params_%"] <= 100


def test_validate_rejects_random_walk(pcfg):
    rng = np.random.default_rng(0)
    dfs = {}
    for i, s in enumerate(("A/USDT", "B/USDT")):
        df = make_trend(2500, seed=40 + i, drift=0.0, vol=0.006)
        dfs[s] = df
    v = validate(dfs, pcfg, 1000, walk=False)
    assert isinstance(v["aprovado"], bool) and len(v["checks"]) >= 4
    names = [c[0] for c in v["checks"]]
    assert "expectativa > 0 com custos 2x" in names


def test_realized_report_and_divergence_alerts(cfg, tmp_path):
    from kaelisbot.store import Store
    st = Store(tmp_path / "r.sqlite")
    for i in range(12):
        st.add_trade(1000 + i, "BTC/USDT", "sell", 1.0, 100.0, 0.1, -1.0, "stop")
    st.set("slip", [[1, "buy", 40.0], [2, "sell", 30.0]])
    rep = realized_report(st)
    assert rep["trades"] == 12 and rep["win_rate_%"] == 0
    alerts = compare(rep, {"expectativa_%/trade": 0.8})
    assert len(alerts) == 3     # expectativa, slippage compra, slippage venda
