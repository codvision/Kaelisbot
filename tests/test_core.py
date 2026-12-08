import pytest

from kaelisbot.backtest import run_backtest
from kaelisbot.config import ConfigError, config_from_dict
from kaelisbot.indicators import adx, atr, ema, rsi
from kaelisbot.risk import RiskManager
from tests.conftest import make_trend


def test_config_rejects_unknown_and_unsafe():
    with pytest.raises(ConfigError):
        config_from_dict({"risk": {"risk_per_trade_pcnt": 1}})
    with pytest.raises(ConfigError):
        config_from_dict({"risk": {"risk_per_trade_pct": 50}})
    with pytest.raises(ConfigError):
        config_from_dict({"mode": "yolo"})
    with pytest.raises(ConfigError):
        config_from_dict({"exchanges": {"kraken": {}}})


def test_indicators_ranges():
    df = make_trend()
    assert 0 <= rsi(df["close"]).min() and rsi(df["close"]).max() <= 100
    assert atr(df).iloc[-1] > 0
    assert 0 <= adx(df).iloc[-1] <= 100
    assert ema(df["close"], 10).iloc[-1] > 0


def test_position_size_respects_risk_and_caps(cfg):
    rm = RiskManager(cfg.risk, cfg.costs)
    amt, _ = rm.position_size(1000, 1000, 100.0, 95.0)
    loss = amt * (100 - 95) + amt * 100 * (2 * 0.1 + 0.05) / 100
    assert loss == pytest.approx(10.0, rel=1e-6)           # 1% de 1000
    amt2, _ = rm.position_size(1000, 1000, 100.0, 99.0)    # stop curto -> cap de 25%
    assert amt2 * 100 <= 250.0001
    assert rm.position_size(1000, 1000, 100.0, 100.5)[0] == 0   # stop acima da entrada
    assert rm.position_size(1000, 1000, 100.0, 99.9)[0] == 0    # stop curto demais
    assert rm.position_size(1000, 10, 100.0, 95.0)[0] * 100 <= 10  # limitado ao saldo


def test_risk_halts():
    from kaelisbot.config import CostsCfg, RiskCfg
    rm = RiskManager(RiskCfg(), CostsCfg())
    assert rm.evaluate(1000, 1000, 1000).allow_entries
    assert rm.evaluate(870, 1000, 900).halt                  # drawdown 13%
    v = rm.evaluate(960, 1000, 1000)                         # -4% no dia
    assert not v.allow_entries and not v.halt


def test_backtest_runs_and_has_no_lookahead(cfg):
    df = make_trend(900, seed=3)
    res = run_backtest(df, cfg, 1000)
    s = res.summary(1000)
    assert s["trades"] >= 1
    assert all(t["i_in"] >= 1 for t in res.trades)           # nunca entra no candle do sinal
    assert res.equity.min() > 0


def test_example_config_loads_and_yaml_off_is_handled(tmp_path):
    from pathlib import Path
    from kaelisbot.config import load_config
    cfg = load_config(Path(__file__).parent.parent / "config.example.yaml")
    assert cfg.mode == "paper" and cfg.ml.mode == "off" and cfg.enabled_strategies == ["trend"]
    y = tmp_path / "c.yaml"
    y.write_text("ml:\n  mode: off\n")          # sem aspas: o YAML devolve False
    assert load_config(y).ml.mode == "off"
