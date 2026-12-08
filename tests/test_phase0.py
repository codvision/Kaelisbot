import ccxt
import pytest

from kaelisbot.config import CostsCfg, ExchangeCfg, ExecutionCfg
from kaelisbot.exchange import Fill, LiveExchange
from tests.conftest import make_trend
from tests.test_engine import build, force_entry_df


def enter(eng, store, client, df):
    for cut in range(300, len(df)):
        client.df = df.iloc[:cut + 1]
        store.delete("last_candle:BTC/USDT")
        eng.tick(float(client.df["ts"].iloc[-1]) / 1000 + 3605)
        if store.positions():
            return store.positions()["BTC/USDT"]
    raise AssertionError("sem entrada")


def test_native_stop_created_and_executes_without_software(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    pos = enter(eng, store, client, df)
    assert pos.stop_order_id and pos.stop_order_price == pytest.approx(pos.stop)
    client.price = pos.stop * 0.995          # preço cruza o stop
    sold = []
    orig = eng.ex.sell
    eng.ex.sell = lambda *a, **k: (sold.append(1), orig(*a, **k))[1]
    eng.tick(pos.opened_at + 99999)
    assert not store.positions()
    assert not sold                            # saiu pela ordem nativa, não pelo software
    assert store.trades(1)[0][7] == "native_stop"
    assert store.get("paper_base:BTC/USDT") < 1e-4


def test_trailing_moves_native_stop(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    pos = enter(eng, store, client, df)
    old_id, old_stop = pos.stop_order_id, pos.stop_order_price
    client.price = pos.entry_price * 1.15     # sobe forte -> stop sobe
    eng.tick(pos.opened_at + 99999)
    new = store.positions()["BTC/USDT"]
    assert new.stop > old_stop
    assert new.stop_order_id != old_id and new.stop_order_price == pytest.approx(new.stop)
    assert list(store.get("paper_stops")) == [new.stop_order_id]   # um único stop vivo


def test_software_close_cancels_native_stop(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    enter(eng, store, client, df)
    eng._close("BTC/USDT", "manual")
    assert not store.positions()
    assert store.get("paper_stops") == {}


def test_backstop_when_native_stop_fails_to_fill(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    pos = enter(eng, store, client, df)
    eng.ex.stop_status = lambda s, i: ("open", None)           # exchange não executou (gap)
    client.price = pos.stop * 0.97                              # >1% abaixo do stop
    eng.tick(pos.opened_at + 99999)
    assert not store.positions()
    assert store.trades(1)[0][7] == "stop_backstop"


def test_crash_after_buy_is_recovered_on_restart(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    real_buy = eng.ex.buy

    def buy_then_crash(*a, **k):
        real_buy(*a, **k)
        raise ConnectionError("rede caiu depois da ordem")

    eng.ex.buy = buy_then_crash
    # impede a resolução imediata para simular queda do processo
    eng._resolve_intents = lambda only=None: None
    for cut in range(300, len(df)):
        client.df = df.iloc[:cut + 1]
        store.delete("last_candle:BTC/USDT")
        eng.tick(float(client.df["ts"].iloc[-1]) / 1000 + 3605)
        if store.get("intent:BTC/USDT"):
            break
    assert store.get("intent:BTC/USDT") and not store.positions()
    assert store.get("paper_base:BTC/USDT") > 0               # comprou na exchange, bot não registrou
    eng2, _, _ = build(cfg, df)                                # "reinício"
    eng2.start()
    pos = store.positions()["BTC/USDT"]
    assert pos.amount == pytest.approx(store.get("paper_base:BTC/USDT"))
    assert store.get("intent:BTC/USDT") is None


def test_partial_sell_keeps_remainder(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    pos = enter(eng, store, client, df)
    real = eng.ex.sell

    def half(sym, amount, client_id=None):
        return real(sym, amount / 2, client_id)

    eng.ex.sell = half
    eng.ex.cancel_stop(pos.symbol, pos.stop_order_id)
    pos.stop_order_id = ""
    store.save_position(pos)
    eng._close("BTC/USDT", "manual")
    left = store.positions()["BTC/USDT"]
    assert left.amount == pytest.approx(pos.amount / 2, rel=1e-3)
    assert left.entry_cost == pytest.approx(pos.entry_cost / 2, rel=1e-3)


def test_data_guard_blocks_gappy_candles(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    sub = df.iloc[:380].copy()
    assert eng._data_ok(sub, "BTC/USDT")
    gappy = sub.drop(sub.index[-10])
    assert not eng._data_ok(gappy, "BTC/USDT")


# ---------- LiveExchange com cliente ccxt falso: confere os parâmetros enviados ----------
class RecClient:
    def __init__(self, fail_cancel=None, order=None):
        self.calls, self.fail_cancel, self.order = [], fail_cancel, order
        self.markets = {"BTC/USDT": {"spot": True, "active": True}}

    def load_markets(self): pass
    def market(self, s): return {"base": "BTC", "quote": "USDT", "limits": {"amount": {"min": 0.0001}, "cost": {"min": 5.0}}}
    def amount_to_precision(self, s, a): return str(round(a, 5))
    def price_to_precision(self, s, p): return str(round(p, 2))
    def cost_to_precision(self, s, c): return str(round(c, 2))
    def fetch_balance(self): return {"free": {"BTC": 1.0, "USDT": 500.0}, "total": {"BTC": 1.0, "USDT": 500.0}}
    def create_order(self, *a):
        self.calls.append(("create_order", a)); return {"id": "42", "status": "open"}
    def create_market_buy_order_with_cost(self, *a):
        self.calls.append(("buy_cost", a))
        return {"id": "7", "status": "closed", "filled": 0.01, "cost": 600.0, "average": 60000.0,
                "fees": [{"currency": "BTC", "cost": 0.00001}]}
    def cancel_order(self, *a):
        self.calls.append(("cancel", a))
        if self.fail_cancel: raise self.fail_cancel
    def fetch_order(self, id, symbol=None, params=None):
        self.calls.append(("fetch", (id, symbol, params)))
        if isinstance(self.order, Exception): raise self.order
        return self.order


def live(name, client):
    return LiveExchange(name, ExchangeCfg(), CostsCfg(), ExecutionCfg(), client=client)


def test_binance_stop_is_stop_loss_limit_with_buffer():
    c = RecClient(); ex = live("binance", c)
    assert ex.place_stop("BTC/USDT", 0.5, 60000) == "42"
    _, (sym, typ, side, amt, lim, params) = c.calls[-1]
    assert (typ, side, amt) == ("STOP_LOSS_LIMIT", "sell", 0.5)
    assert params["stopPrice"] == 60000.0 and lim == pytest.approx(60000 * 0.992)
    assert params["timeInForce"] == "GTC" and params["clientOrderId"].startswith("kb")


def test_okx_stop_is_conditional_cash_and_orders_use_cash_mode():
    c = RecClient(); ex = live("okx", c)
    ex.place_stop("BTC/USDT", 0.5, 60000)
    _, (_, typ, _, _, price, params) = c.calls[-1]
    assert typ == "market" and price is None
    assert params["stopLossPrice"] == 60000.0 and params["tdMode"] == "cash"
    f = ex.buy("BTC/USDT", 0.01, 60000, client_id="kbabc")
    _, (_, cost, p) = c.calls[-1]
    assert p == {"clientOrderId": "kbabc", "tdMode": "cash"} and cost == 600.0
    assert f.amount == pytest.approx(0.01 - 0.00001)                # taxa em BTC reduz o líquido
    assert len(("kbabc" + "x" * 20)) <= 32 and ex.free_base("BTC/USDT") == 1.0


def test_stop_amount_clamped_to_free_balance():
    c = RecClient(); ex = live("binance", c)
    ex.place_stop("BTC/USDT", 5.0, 60000)
    assert c.calls[-1][1][3] == 1.0


def test_cancel_stop_reports_fill_when_already_executed():
    done = {"id": "42", "status": "closed", "filled": 0.5, "cost": 29900.0, "average": 59800.0, "side": "sell",
            "fees": [{"currency": "USDT", "cost": 29.9}]}
    c = RecClient(fail_cancel=ccxt.OrderNotFound("x"), order=done); ex = live("binance", c)
    fill = ex.cancel_stop("BTC/USDT", "42")
    assert isinstance(fill, Fill) and fill.price == 59800.0 and fill.fee_quote == 29.9


def test_find_order_none_when_not_found_and_filled_when_found():
    ex = live("binance", RecClient(order=ccxt.OrderNotFound("x")))
    assert ex.find_order("BTC/USDT", "kb1") == ("none", None)
    o = {"id": "9", "status": "closed", "filled": 0.01, "cost": 600.0, "average": 60000.0, "side": "buy",
         "fees": [{"currency": "BTC", "cost": 0.00001}]}
    c = RecClient(order=o); ex = live("binance", c)
    st, fill = ex.find_order("BTC/USDT", "kb1")
    assert st == "filled" and fill.amount == pytest.approx(0.00999)
    assert c.calls[0][1][2] == {"clientOrderId": "kb1"}
