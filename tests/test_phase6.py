import json
import logging
import sqlite3
import time

import pytest

from kaelisbot import ops
from kaelisbot.config import config_from_dict
from kaelisbot.store import Store
from kaelisbot.vault import secret
from tests.test_engine import build, force_entry_df
from tests.test_phase0 import enter


def test_migration_upgrades_legacy_db_and_is_idempotent(tmp_path):
    p = tmp_path / "old.sqlite"
    db = sqlite3.connect(p)
    db.executescript("""CREATE TABLE kv(k TEXT PRIMARY KEY, v TEXT); CREATE TABLE positions(symbol TEXT PRIMARY KEY, body TEXT);
        CREATE TABLE trades(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, symbol TEXT, side TEXT, amount REAL, price REAL,
        fee REAL, pnl REAL, reason TEXT); CREATE TABLE equity(ts REAL, equity REAL);
        INSERT INTO trades(ts,symbol,side,amount,price,fee,pnl,reason) VALUES(1,'X','sell',1,1,0,5,'old');""")
    db.commit(); db.close()
    s = Store(p)
    assert s.db.execute("PRAGMA user_version").fetchone()[0] == Store.SCHEMA_VERSION
    assert s.recent_pnls(10, "trend") == [5.0]          # linha antiga ganhou strategy='trend'
    s.add_decision(1, "X", "trend", "skip", "teste")
    Store(p)                                              # reabrir não quebra nada
    assert len(Store(p).decisions(5)) == 1


def test_audit_trail_explains_entries_and_skips(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    pos = enter(eng, store, client, df)
    decs = store.decisions(20)
    assert any(d[3] == "enter" and "breakout" in d[4] for d in decs)
    client.price = pos.stop * 0.99
    eng.tick(pos.opened_at + 99999)
    assert any(d[3] == "exit" for d in store.decisions(20))
    # sinal descartado também fica registrado, com o motivo
    eng2, store2, client2 = build(config_from_dict({"data_dir": str(cfg.data_path / "z"), "strategy": {"adx_min": 15},
                                                    "exchanges": {"binance": {"capital": 1000, "symbols": ["BTC/USDT"]}},
                                                    "execution": {"min_24h_volume_quote": 1e12}}), df)
    t0 = client2.fetch_ticker
    client2.fetch_ticker = lambda s: {**t0(s), "quoteVolume": 5e6}
    with pytest.raises(AssertionError):
        enter(eng2, store2, client2, df)
    skips = [d for d in store2.decisions(50) if d[3] == "skip"]
    assert skips and "liquidez" in skips[0][4]


def test_backup_is_consistent_and_rotates(cfg, tmp_path):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    enter(eng, store, client, df)
    for i in range(5):
        ops.backup_rotate(store, cfg, "binance", keep=3)
        time.sleep(1.1)
    files = sorted((cfg.data_path / "backups").glob("binance_*.sqlite"))
    assert len(files) == 3
    assert Store(files[-1]).positions().keys() == store.positions().keys()


def test_review_disables_strategy_that_leaves_expected_range(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    ops.save_baseline(cfg, "trend", {"expectativa_%/trade": 0.8, "win_rate_%": 40, "max_drawdown_%": 5})
    now = time.time()
    for i in range(30):                                   # 30 trades reais claramente piores que o esperado
        store.add_trade(now - i, "BTC/USDT", "sell", 1.0, 100.0, 0.1, -1.0 - (i % 3) * 0.2, "stop", "trend")
    v = ops.review_strategies(store, cfg, now)["trend"]
    assert v["veredito"] == "desligar" and v["real_%"] < 0
    # sem baseline ou com pouca amostra: nunca desliga
    store2 = Store(cfg.data_path / "other.sqlite")
    assert ops.review_strategies(store2, cfg, now)["trend"]["veredito"] == "amostra_pequena"
    ops.baseline_path(cfg).unlink()
    assert ops.review_strategies(store, cfg, now)["trend"]["veredito"] == "sem_baseline"


def test_daily_tasks_report_backup_and_monthly_review_disable(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    sent = []
    eng.notify.send = sent.append
    ops.save_baseline(cfg, "trend", {"expectativa_%/trade": 0.8, "win_rate_%": 40, "max_drawdown_%": 5})
    t = time.mktime(time.strptime("2026-02-28 12:00", "%Y-%m-%d %H:%M"))
    for i in range(30):
        store.add_trade(t - 86400 * 5 - i, "BTC/USDT", "sell", 1.0, 100.0, 0.1, -1.5, "stop", "trend")
    ops.daily_tasks(eng, t)                              # primeira chamada só marca o dia
    assert not sent
    ops.daily_tasks(eng, t + 86400)                      # 1º de março: relatório + revisão mensal
    assert any("Diário" in m for m in sent) and any("DESLIGADA" in m for m in sent)
    assert store.get("strategy_off:trend")
    assert list((cfg.data_path / "backups").glob("*.sqlite"))


def test_disabled_strategy_does_not_open_positions(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    store.set("strategy_off:trend", "revisão")
    with pytest.raises(AssertionError):
        enter(eng, store, client, df)


def test_dashboard_renders_and_escapes(cfg):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    enter(eng, store, client, df)
    store.add_decision(time.time(), "BTC/USDT", "trend", "skip", "<script>alert(1)</script>")
    store.add_equity(1.0, 1000.0); store.add_equity(2.0, 1010.0)
    store.backup_to(cfg.data_path / "binance.sqlite")      # o painel lê <exchange>.sqlite
    out = ops.render_dashboard(cfg)
    assert "Posições abertas" in out and "BTC/USDT" in out and "polyline" in out
    assert "<script>alert(1)</script>" not in out and "&lt;script&gt;" in out


def test_secret_from_env_and_file(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("KB_TEST", raising=False)
    assert secret("KB_TEST") is None
    f = tmp_path / "s"; f.write_text("abc123\n"); f.chmod(0o600)
    monkeypatch.setenv("KB_TEST_FILE", str(f))
    assert secret("KB_TEST") == "abc123"
    monkeypatch.setenv("KB_TEST", "direto")
    assert secret("KB_TEST") == "direto"                  # variável direta tem prioridade
    monkeypatch.delenv("KB_TEST")
    f.chmod(0o644)
    with caplog.at_level(logging.WARNING):
        secret("KB_TEST")
    assert "legível por outros" in caplog.text


def test_json_log_and_config_snapshot(cfg, tmp_path):
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "olá %s", ("mundo",), None)
    assert json.loads(ops.JsonFormatter().format(rec))["msg"] == "olá mundo"
    y = tmp_path / "config.yaml"; y.write_text("mode: paper\n")
    h1 = ops.snapshot_config(y, cfg)
    ops.snapshot_config(y, cfg)                            # sem mudança: não duplica
    assert len(list((cfg.data_path / "config_history").glob("*.yaml"))) == 1
    y.write_text("mode: paper\nloop_seconds: 20\n")
    assert ops.snapshot_config(y, cfg) != h1
    assert len(list((cfg.data_path / "config_history").glob("*.yaml"))) == 2
