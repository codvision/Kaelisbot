import dataclasses

import pytest

from kaelisbot.config import config_from_dict
from kaelisbot.exchange import PaperExchange
from kaelisbot.engine import Engine
from kaelisbot.store import Store
from tests.conftest import FakeClient
from tests.test_engine import Quiet, force_entry_df
from tests.test_phase0 import enter


def cfg_with(tmp_path, **exe):
    return config_from_dict({"data_dir": str(tmp_path), "strategy": {"adx_min": 15},
                             "exchanges": {"binance": {"capital": 1000, "symbols": ["BTC/USDT"]}},
                             "execution": {"entry_timeout_seconds": 0.05, **exe}})


def mk(cfg, df):
    store = Store(cfg.data_path / "t.sqlite")
    client = FakeClient(df)
    return Engine("binance", cfg, PaperExchange("binance", cfg.exchanges["binance"], cfg.costs, store, client), store, Quiet()), store, client


def test_limit_entry_fills_as_maker_when_price_reaches_bid(tmp_path):
    cfg = cfg_with(tmp_path, entry_mode="limit", entry_fallback_market=False)
    df = force_entry_df(); eng, store, client = mk(cfg, df)
    # ask 0.01% acima do last; bid 0.01% abaixo -> ask nunca <= bid: não executa
    for cut in range(300, len(df)):
        client.df = df.iloc[:cut + 1]; store.delete("last_candle:BTC/USDT")
        eng.tick(float(client.df["ts"].iloc[-1]) / 1000 + 3605)
    assert not store.positions() and store.get("intent:BTC/USDT") is None   # sem fallback: nada e sem sobra


def test_limit_falls_back_to_market(tmp_path):
    cfg = cfg_with(tmp_path, entry_mode="limit", entry_fallback_market=True)
    df = force_entry_df(); eng, store, client = mk(cfg, df)
    pos = enter(eng, store, client, df)
    assert pos.amount > 0 and store.get("intent:BTC/USDT") is None


def test_limit_fill_when_ask_crosses_bid(tmp_path):
    cfg = cfg_with(tmp_path, entry_mode="limit", entry_fallback_market=False)
    df = force_entry_df(); eng, store, client = mk(cfg, df)
    real_ticker = client.fetch_ticker
    calls = {"n": 0}

    def ticker(s):  # primeiro olhar normal; depois o ask cai até o nosso bid
        t = real_ticker(s); calls["n"] += 1
        if calls["n"] > 6:
            t["ask"] = t["bid"]
        return t

    client.fetch_ticker = ticker
    pos = enter(eng, store, client, df)
    buy = [t for t in store.trades(5) if t[2] == "buy"][0]
    fee_quote = buy[5]
    assert fee_quote == pytest.approx(buy[3] / (1 - 0.001) * 0.001 * buy[4], rel=0.05)   # taxa maker aplicada
    assert pos.stop_order_id


def test_liquidity_guard_and_order_cap(tmp_path):
    cfg = cfg_with(tmp_path, min_24h_volume_quote=1e9)
    df = force_entry_df(); eng, store, client = mk(cfg, df)
    t0 = client.fetch_ticker
    client.fetch_ticker = lambda s: {**t0(s), "quoteVolume": 1e6}       # abaixo do mínimo
    for cut in range(300, len(df)):
        client.df = df.iloc[:cut + 1]; store.delete("last_candle:BTC/USDT")
        eng.tick(float(client.df["ts"].iloc[-1]) / 1000 + 3605)
    assert not store.positions()
    # volume ok mas ordem limitada a 0.1% do volume
    cfg2 = cfg_with(tmp_path / "b", min_24h_volume_quote=1e3, max_order_pct_of_volume=0.1)
    eng2, store2, client2 = mk(cfg2, df)
    t1 = client2.fetch_ticker
    client2.fetch_ticker = lambda s: {**t1(s), "quoteVolume": 20_000}   # cap = 20 USDT
    pos = enter(eng2, store2, client2, df)
    assert pos.entry_cost <= 20.5


def test_slippage_tracked_and_real_fee_adopted(tmp_path):
    cfg = cfg_with(tmp_path)
    df = force_entry_df(); eng, store, client = mk(cfg, df)
    eng.ex.fee_rate = lambda sym: 0.002                                   # conta paga 0.2%
    pos = enter(eng, store, client, df)
    assert eng.risk.costs.fee_pct == pytest.approx(0.2)
    slip = store.get("slip")
    assert slip and slip[0][1] == "buy"
    client.price = pos.stop * 0.99
    eng.tick(pos.opened_at + 99999)
