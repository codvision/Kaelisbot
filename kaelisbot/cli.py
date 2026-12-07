"""CLI: kaelisbot run | check | backtest | status | halt | resume"""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import sys
import time
from pathlib import Path

from .config import ConfigError, load_config


def _env() -> None:
    envf = Path(".env")
    if envf.exists():
        for line in envf.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _logging(cfg) -> None:
    Path("logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    root = logging.getLogger()
    root.setLevel(cfg.log_level)
    for h in (logging.StreamHandler(sys.stdout),
              logging.handlers.RotatingFileHandler("logs/kaelisbot.log", maxBytes=5_000_000, backupCount=5)):
        h.setFormatter(fmt)
        root.addHandler(h)


def cmd_run(cfg, a) -> int:
    from .engine import run_forever
    if a.mode:
        cfg.mode = a.mode
    _logging(cfg)
    if cfg.mode == "live":
        logging.getLogger().warning("MODO LIVE — dinheiro real")
    run_forever(cfg)
    return 0


def cmd_check(cfg, a) -> int:
    """Valida chaves, saldo e pares sem enviar nenhuma ordem."""
    from .exchange import LiveExchange
    ok = True
    for name, x in cfg.exchanges.items():
        if not x.enabled:
            continue
        try:
            ex = LiveExchange(name, x, cfg.costs)
            ex.load()
            bal = ex.free_quote()
            bad = [s for s in x.symbols if not ex.tradable(s)]
            print(f"[{name}] chaves OK | saldo livre {x.quote}: {bal:.2f} | capital do bot: {min(x.capital, bal):.2f}")
            if bad:
                ok = False
                print(f"[{name}] pares inválidos: {bad}")
            if bal < x.capital:
                print(f"[{name}] aviso: saldo menor que o capital configurado")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"[{name}] FALHA: {type(e).__name__}: {e}")
    print("\nLembrete: confirme no painel da exchange que a chave NÃO tem permissão de saque e está restrita ao IP do servidor.")
    return 0 if ok else 1


def cmd_backtest(cfg, a) -> int:
    from .backtest import fetch_history, run_backtest
    from .config import ExchangeCfg
    from .exchange import BaseExchange, public_client
    import pandas as pd
    if a.csv:
        df = pd.read_csv(a.csv)[["ts", "open", "high", "low", "close", "volume"]]
    else:
        ex = BaseExchange(a.exchange, cfg.exchanges.get(a.exchange) or ExchangeCfg(),
                          public_client(a.exchange))
        df = fetch_history(ex, a.symbol, cfg.strategy.timeframe, a.days)
    print(f"{len(df)} candles {cfg.strategy.timeframe}")
    res = run_backtest(df, cfg, a.capital)
    for k, v in res.summary(a.capital).items():
        print(f"  {k:>16}: {v}")
    bh = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
    print(f"  {'buy&hold_%':>16}: {bh:.2f}")
    print("\nAviso: desempenho passado não garante resultado futuro. Valide em paper antes do live.")
    return 0


def cmd_status(cfg, a) -> int:
    from .store import Store
    for name in cfg.exchanges:
        p = cfg.data_path / f"{name}.sqlite"
        if not p.exists():
            continue
        s = Store(p)
        print(f"== {name} ==  halted={s.get('halted')}  capital_inicial={s.get('start_capital')}  pnl_realizado={s.realized_pnl():+.2f}")
        for sym, pos in s.positions().items():
            print(f"  ABERTA {sym}: qtd={pos.amount:.6g} entrada={pos.entry_price:.6g} stop={pos.stop:.6g}")
        for t in s.trades(a.n):
            print(f"  {time.strftime('%m-%d %H:%M', time.gmtime(t[0]))} {t[2]:4} {t[1]:10} qtd={t[3]:.6g} @ {t[4]:.6g} pnl={t[6]:+.2f} {t[7]}")
    return 0


def cmd_halt(cfg, a) -> int:
    for name in cfg.exchanges:
        (cfg.data_path / f"HALT.{name}").write_text("halt\n")
    print("Novas entradas bloqueadas. Posições abertas continuam sendo gerenciadas (stops).")
    return 0


def cmd_resume(cfg, a) -> int:
    from .store import Store
    for name in cfg.exchanges:
        (cfg.data_path / f"HALT.{name}").unlink(missing_ok=True)
        p = cfg.data_path / f"{name}.sqlite"
        if p.exists():
            s = Store(p)
            s.delete("halted")
            s.set("reset_peak", True)
    print("Retomado: trava removida e pico de capital reiniciado.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kaelisbot", description="Kaelisbot — trading automático Binance/OKX")
    ap.add_argument("-c", "--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--mode", choices=["paper", "live"])
    sub.add_parser("check")
    b = sub.add_parser("backtest")
    b.add_argument("--exchange", default="binance", choices=["binance", "okx"])
    b.add_argument("--symbol", default="BTC/USDT"); b.add_argument("--days", type=int, default=365)
    b.add_argument("--csv"); b.add_argument("--capital", type=float, default=1000.0)
    st = sub.add_parser("status"); st.add_argument("-n", type=int, default=15)
    sub.add_parser("halt"); sub.add_parser("resume")
    a = ap.parse_args(argv)
    _env()
    try:
        cfg = load_config(a.config)
    except ConfigError as e:
        print(f"Erro de configuração: {e}", file=sys.stderr)
        return 2
    return {"run": cmd_run, "check": cmd_check, "backtest": cmd_backtest, "status": cmd_status,
            "halt": cmd_halt, "resume": cmd_resume}[a.cmd](cfg, a)


if __name__ == "__main__":
    raise SystemExit(main())
