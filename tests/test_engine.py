import time

import pytest

from kaelisbot.engine import Engine
from kaelisbot.exchange import PaperExchange
from kaelisbot.store import Store
from tests.conftest import FakeClient, make_trend


class Quiet:
    msgs: list = []
    def send(self, t): self.msgs.append(t)


def build(cfg, df, price=None):
    store = Store(cfg.data_path / "t.sqlite")
    client = FakeClient(df, price)
    ex = PaperExchange("binance", cfg.exchanges["binance"], cfg.costs, store, client)
    return Engine("binance", cfg, ex, store, Quiet()), store, client


def now_for(df):  # relógio logo após o último candle fechar
    return float(df["ts"].iloc[-1]) / 1000 + 3600 + 5


def force_entry_df():
    df = make_trend(400, seed=5, drift=0.003)
    return df


def test_enter_then_stop_out(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    # candle "forming" extra para o último fechado ser o fim de df
    t = now_for(df)
    # procura um instante em que a estratégia dá sinal
    entered = False
    for cut in range(300, 400):
        sub = df.iloc[:cut + 1]
        client.df = sub
        store.delete("last_candle:BTC/USDT")
        eng.tick(float(sub["ts"].iloc[-1]) / 1000 + 3600 + 5)
        if store.positions():
            entered = True
            break
    assert entered, "estratégia deveria entrar em tendência forte sintética"
    pos = store.positions()["BTC/USDT"]
    assert pos.stop < pos.entry_price
    assert store.get("paper_quote") < 1000
    # risco por operação ≈ 1% do capital
    assert (pos.entry_price - pos.stop) * pos.amount <= 1000 * 0.0125
    # derruba preço abaixo do stop -> saída automática
    client.price = pos.stop * 0.99
    eng.tick(time.time())
    assert not store.positions()
    pnl = store.realized_pnl()
    assert pnl < 0 and abs(pnl) < 1000 * 0.03    # perda limitada
    assert store.get("paper_base:BTC/USDT") == pytest.approx(0, abs=1e-4)  # poeira de arredondamento


def test_drawdown_halt_flattens_and_blocks(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    for cut in range(300, 400):
        client.df = df.iloc[:cut + 1]
        store.delete("last_candle:BTC/USDT")
        eng.tick(float(client.df["ts"].iloc[-1]) / 1000 + 3605)
        if store.positions():
            break
    assert store.positions()
    # simula perda realizada enorme -> drawdown além do limite
    store.add_trade(time.time(), "X", "sell", 1, 1, 0, -150.0, "test")
    client.price = None
    eng.tick(time.time())
    assert store.get("halted")
    assert not store.positions()
    eng.tick(time.time())  # continua travado, sem novas entradas
    assert not store.positions()


def test_halt_file_blocks_entries(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    eng.halt_file.write_text("x")
    for cut in range(300, 400):
        client.df = df.iloc[:cut + 1]
        store.delete("last_candle:BTC/USDT")
        eng.tick(float(client.df["ts"].iloc[-1]) / 1000 + 3605)
    assert not store.positions()


def test_state_survives_restart(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    for cut in range(300, 400):
        client.df = df.iloc[:cut + 1]
        store.delete("last_candle:BTC/USDT")
        eng.tick(float(client.df["ts"].iloc[-1]) / 1000 + 3605)
        if store.positions():
            break
    sym_pos = store.positions()
    store2 = Store(cfg.data_path / "t.sqlite")
    assert store2.positions() == sym_pos
