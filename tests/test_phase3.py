import math

import numpy as np
import pandas as pd
import pytest

from kaelisbot import adaptive as ad
from kaelisbot.backtest import prepare_symbol, run_portfolio
from kaelisbot.config import RiskCfg, config_from_dict
from kaelisbot.risk import RiskManager
from tests.conftest import make_trend
from tests.test_engine import build, force_entry_df
from tests.test_phase0 import enter

R = RiskCfg()


def test_multipliers_only_reduce_risk():
    assert ad.vol_mult(30, R) == 1.0                       # calmo: nunca > 1
    assert ad.vol_mult(120, R) == pytest.approx(0.5)
    assert ad.vol_mult(1000, R) == R.vol_mult_min
    assert ad.vol_mult(float("nan"), R) == 1.0
    assert ad.regime_mult(90, 100, R) == R.bear_risk_mult and ad.regime_mult(110, 100, R) == 1.0
    assert ad.vol_spike(90, 25, R) and not ad.vol_spike(30, 25, R)
    assert ad.streak_mult([1, -1, -1, -1], R) == R.loss_streak_mult
    assert ad.streak_mult([-1, -1, 1], R) == 1.0


def test_kelly_reduces_when_edge_is_weak():
    good = [3.0, -1.0] * 30                                # p=.5, b=3 -> f alto -> mantém 1.0
    bad = [1.0, -1.0, -1.0] * 20                           # edge negativa -> piso
    assert ad.kelly_mult(good, R) == 1.0
    assert ad.kelly_mult(bad, R) == R.kelly_floor
    assert ad.kelly_mult([1.0, -1.0], R) == 1.0            # amostra pequena: sem ajuste


def test_correlation():
    a = np.random.default_rng(1).normal(size=200)
    assert ad.corr(a, a * 2 + 0.1) > 0.99
    assert abs(ad.corr(a, np.random.default_rng(2).normal(size=200))) < 0.3
    assert ad.corr(a[:10], a[:10]) == 0.0                  # amostra curta


def test_position_size_scaled_and_cluster_capped(cfg):
    rm = RiskManager(cfg.risk, cfg.costs)
    full, _ = rm.position_size(1000, 1000, 100.0, 95.0)
    half, _ = rm.position_size(1000, 1000, 100.0, 95.0, risk_mult=0.5)
    assert half == pytest.approx(full / 2, rel=1e-6)
    some, _ = rm.position_size(1000, 1000, 100.0, 95.0, cluster_risk_pct=1.5)   # cap 2.0 -> sobra 0.5
    assert some == pytest.approx(full / 2, rel=1e-6)
    assert rm.position_size(1000, 1000, 100.0, 95.0, cluster_risk_pct=2.0)[0] == 0


def test_engine_reduces_size_in_bear_regime_and_blocks_on_spike(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    eng.cfg.risk.bear_risk_mult = 0.5
    # histórico "de baixa" para a referência: preço atual abaixo da EMA200
    import kaelisbot.engine as E
    orig = E.ad.regime_mult
    E.ad.regime_mult = lambda c, e, r: 0.5
    try:
        pos = enter(eng, store, client, df)
    finally:
        E.ad.regime_mult = orig
    risk_pct = (pos.entry_price - pos.stop) * pos.amount / 1000 * 100
    assert risk_pct < 0.75 or pos.entry_cost <= 250        # metade do 1% (ou limitado pelo teto de posição)
    # spike de volatilidade bloqueia
    eng2, store2, client2 = build(cfg.__class__(**{**cfg.__dict__, "data_dir": str(cfg.data_path / "x")}), df)
    E.ad.vol_spike = lambda a, b, r: True
    try:
        with pytest.raises(AssertionError):
            enter(eng2, store2, client2, df)
    finally:
        E.ad.vol_spike = ad.vol_spike


def test_backtest_adaptive_does_not_increase_risk():
    base = {"strategy": {"adx_min": 15}}
    off = config_from_dict({**base, "risk": {"vol_target_annual_pct": 0, "vol_spike_ratio": 0, "loss_streak_n": 0,
                                             "kelly_fraction": 0, "bear_risk_mult": 1.0}})
    on = config_from_dict(base)
    dfs = {s: make_trend(2500, seed=90 + i, drift=0.0004, vol=0.012) for i, s in enumerate(["BTC/USDT", "ETH/USDT"])}
    p_off = {s: prepare_symbol(d, off.strategy) for s, d in dfs.items()}
    p_on = {s: prepare_symbol(d, on.strategy) for s, d in dfs.items()}
    a = run_portfolio(p_off, off, 1000).summary(1000)
    b = run_portfolio(p_on, on, 1000).summary(1000)
    assert b["max_drawdown_%"] <= a["max_drawdown_%"] + 1e-9     # só reduz risco -> DD não piora
