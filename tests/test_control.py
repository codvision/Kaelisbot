import pytest

from kaelisbot.control import TelegramControl, handle_command
from tests.test_engine import build, force_entry_df
from tests.test_phase0 import enter


def test_exposure_cap_limits_size(cfg):
    from kaelisbot.risk import RiskManager
    rm = RiskManager(cfg.risk, cfg.costs)
    amt, _ = rm.position_size(1000, 1000, 100.0, 90.0, invested=550.0)   # cap 60% = 600 -> sobra 50
    assert amt * 100 <= 50.0001
    assert rm.position_size(1000, 1000, 100.0, 90.0, invested=600.0)[0] == 0


def test_flatten_command_sells_everything_and_blocks(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    enter(eng, store, client, df)
    out = handle_command("/flatten", {"binance": eng})
    assert "flatten" in out
    eng.tick(1.0)
    assert not store.positions() and eng.halt_file.exists()
    handle_command("/resume", {"binance": eng})
    eng.tick(1.0)
    assert not eng.halt_file.exists()
    assert "binance" in handle_command("/status", {"binance": eng})


def test_telegram_ignores_other_chats(cfg, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t"); monkeypatch.setenv("TELEGRAM_CHAT_ID", "111")
    df = force_entry_df()
    eng, _, _ = build(cfg, df)
    import threading
    ctl = TelegramControl({"binance": eng}, threading.Event())
    sent = []
    ctl._api = lambda m, **k: sent.append((m, k)) or {}
    ctl.process([{"update_id": 1, "message": {"chat": {"id": 999}, "text": "/flatten"}},
                 {"update_id": 2, "message": {"chat": {"id": 111}, "text": "/halt"}}])
    assert eng.commands.qsize() == 1 and ctl.offset == 3 and len(sent) == 1


def test_crash_after_sell_is_recovered(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    pos = enter(eng, store, client, df)
    real = eng.ex.sell

    def sell_then_crash(*a, **k):
        real(*a, **k)
        raise ConnectionError("rede caiu depois da venda")

    eng.ex.cancel_stop("BTC/USDT", pos.stop_order_id)
    pos.stop_order_id = ""; store.save_position(pos)
    eng.ex.sell = sell_then_crash
    real_resolve = eng._resolve_intents
    eng._resolve_intents = lambda only=None: None        # simula queda do processo
    eng._close("BTC/USDT", "manual")
    assert store.positions() and store.get("intent:BTC/USDT")      # estado ficou defasado
    eng._resolve_intents = real_resolve
    eng.start()                                                      # reinício
    assert not store.positions()                                     # venda recuperada
    assert store.trades(1)[0][2] == "sell"
