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
    from .ops import JsonFormatter
    fmt = JsonFormatter() if cfg.log_json else logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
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
    from .ops import snapshot_config
    logging.getLogger("kaelisbot").info("config hash=%s", snapshot_config(Path(a.config), cfg))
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
            fr = ex.fee_rate(x.symbols[0])
            if fr is not None:
                print(f"[{name}] taxa taker real: {fr*100:.3f}% (config: {cfg.costs.fee_pct}%)" + ("  <- ajuste fee_pct" if fr*100 > cfg.costs.fee_pct else ""))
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


def _load_dfs(cfg, a) -> dict:
    """Histórico por par: de uma pasta de CSVs (BTC-USDT.csv) ou da API pública (com cache em data/history)."""
    import pandas as pd
    from .backtest import fetch_history
    from .config import ExchangeCfg
    from .exchange import BaseExchange, public_client
    syms = [x.strip() for x in a.symbols.split(",")] if a.symbols else list(
        (cfg.exchanges.get(a.exchange) or ExchangeCfg()).symbols)
    out, ex = {}, None
    for sym in syms:
        fname = sym.replace("/", "-") + ".csv"
        if a.csv_dir and (Path(a.csv_dir) / fname).exists():
            out[sym] = pd.read_csv(Path(a.csv_dir) / fname)[["ts", "open", "high", "low", "close", "volume"]]
            continue
        cache = cfg.data_path / "history" / f"{a.exchange}_{cfg.strategy.timeframe}_{fname}"
        if cache.exists() and time.time() - cache.stat().st_mtime < 86400:
            out[sym] = pd.read_csv(cache)
            continue
        ex = ex or BaseExchange(a.exchange, ExchangeCfg(), public_client(a.exchange))
        out[sym] = fetch_history(ex, sym, cfg.strategy.timeframe, a.days)
        cache.parent.mkdir(parents=True, exist_ok=True)
        out[sym].to_csv(cache, index=False)
        print(f"  {sym}: {len(out[sym])} candles")
    return out


def _print_dict(d: dict, indent: int = 2) -> None:
    for k, v in d.items():
        print(f"{' ' * indent}{k:>24}: {v}")


def cmd_portfolio(cfg, a) -> int:
    from .backtest import monte_carlo, prepare_all, run_portfolio
    dfs = _load_dfs(cfg, a)
    res = run_portfolio(prepare_all(dfs, cfg), cfg, a.capital)
    by: dict = {}
    for t in res.trades:
        by.setdefault(t["strat"], []).append(t["pnl"])
    for k, v in by.items():
        print(f"  estratégia {k}: {len(v)} trades, pnl {sum(v):+.2f}")
    print("\n== Portfólio =="); _print_dict(res.summary(a.capital))
    print("\n== Monte Carlo (reamostragem dos trades) =="); _print_dict(monte_carlo(res.trades, max_dd_limit=cfg.risk.max_drawdown_pct))
    return 0


def cmd_walkforward(cfg, a) -> int:
    from .backtest import walk_forward
    wf = walk_forward(_load_dfs(cfg, a), cfg, initial=a.capital)
    for i, w in enumerate(wf.pop("windows"), 1):
        print(f"  janela {i}: treino={w['treino']}%  OOS={w['oos_retorno_%']}% (dd {w['oos_dd_%']}%, {w['oos_trades']} trades)  params={w['params']}")
    wf.pop("trades")
    print("\n== Fora da amostra =="); _print_dict(wf)
    return 0


def cmd_validate(cfg, a) -> int:
    """Critérios de promoção para o live (Fase 1 do ROADMAP)."""
    from .backtest import validate
    v = validate(_load_dfs(cfg, a), cfg, a.capital, walk=not a.fast, strategy=a.strategy)
    print("\n== Resumo =="); _print_dict(v["summary"])
    print("\n== Custos 2x =="); _print_dict(v["custos_2x"])
    print("\n== Monte Carlo =="); _print_dict(v["monte_carlo"])
    print("\n== Critérios ==")
    for name, ok, val in v["checks"]:
        print(f"  [{'OK' if ok else 'FALHA'}] {name}: {val}")
    print("\nRESULTADO:", "APROVADO para paper/live pequeno" if v["aprovado"] else "REPROVADO — não use dinheiro real")
    if v["aprovado"]:
        from .ops import save_baseline
        for strat in ([a.strategy] if a.strategy else cfg.enabled_strategies):
            save_baseline(cfg, strat, v["summary"])
        print("Baseline salvo (data/baseline.json): a revisão mensal compara o desempenho real com ele.")
    return 0 if v["aprovado"] else 1


def cmd_report(cfg, a) -> int:
    from .report import realized_report
    from .store import Store
    for name in cfg.exchanges:
        p = cfg.data_path / f"{name}.sqlite"
        if p.exists():
            print(f"== {name} (real/paper) =="); _print_dict(realized_report(Store(p)))
    return 0


def cmd_ml_train(cfg, a) -> int:
    """Treina o meta-modelo, valida com purged k-fold e salva (aprovado ou não; só shadow se não aprovado)."""
    from .ml import meta
    dfs = _load_dfs(cfg, a)
    ref = cfg.risk.reference_symbol if cfg.risk.reference_symbol in dfs else next(iter(dfs))
    reg = meta.fit_regime(dfs, cfg, ref)
    d = meta.build_dataset(dfs, cfg, a.strategy, reg, ref)
    print(f"{len(d)} eventos de sinal ({a.strategy}) para treino")
    if len(d) < cfg.ml.min_events:
        print(f"RECUSADO: mínimo {cfg.ml.min_events} eventos (use mais pares/dias). Amostra pequena = modelo que decora ruído.")
        return 1
    cv = meta.cross_validate(d, cfg)
    for f in cv["folds"]:
        print("  fold:", f)
    print("\n== Critérios (fora da amostra, purged k-fold) ==")
    for name, ok, val in cv["checks"]:
        print(f"  [{'OK' if ok else 'FALHA'}] {name}: {val}")
    art = meta.train_final(d, cfg, reg, cv, a.strategy)
    replaced = meta.save_model(art, cfg, a.strategy)
    print(f"\nModelo {'salvo' if replaced else 'NÃO substituído (pior que o atual)'} | aprovado no CV: {cv['aprovado']}")
    print("Próximo passo: ml.mode: shadow por >= 8 semanas; só então active." if cv["aprovado"] else
          "Não aprovado: use no máximo em shadow para coletar evidência, ou não use.")
    return 0 if cv["aprovado"] else 1


def cmd_ml_report(cfg, a) -> int:
    from .ml.runtime import MLRuntime
    from .store import Store
    for name in cfg.exchanges:
        p = cfg.data_path / f"{name}.sqlite"
        if p.exists():
            for strat in cfg.enabled_strategies:
                print(f"== {name} / {strat} =="); _print_dict(MLRuntime(cfg, Store(p), strat).report())
    return 0


def cmd_dashboard(cfg, a) -> int:
    from .ops import render_dashboard
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_dashboard(cfg))
    print(f"painel gerado em {out}")
    return 0


def cmd_serve(cfg, a) -> int:
    """Painel somente leitura em 127.0.0.1 (acesse por túnel SSH: ssh -L 8787:127.0.0.1:8787 servidor)."""
    import http.server
    from .ops import render_dashboard

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = render_dashboard(cfg).encode()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def log_message(self, *a):  # silencioso
            pass

    print(f"painel em http://127.0.0.1:{a.port} (somente local; use túnel SSH). Ctrl+C para sair")
    http.server.ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
    return 0


def cmd_why(cfg, a) -> int:
    """Trilha de auditoria: por que o bot comprou / vendeu / descartou um sinal."""
    from .store import Store
    for name in cfg.exchanges:
        p = cfg.data_path / f"{name}.sqlite"
        if p.exists():
            print(f"== {name} ==")
            for ts, sym, strat, act, why, det in Store(p).decisions(a.n, a.symbol):
                print(f"  {time.strftime('%m-%d %H:%M', time.gmtime(ts))} {sym:10} {strat:8} {act:5} {why}  {det if det != '{}' else ''}")
    return 0


def cmd_backup(cfg, a) -> int:
    from .ops import backup_rotate
    from .store import Store
    for name in cfg.exchanges:
        p = cfg.data_path / f"{name}.sqlite"
        if p.exists():
            print("backup:", backup_rotate(Store(p), cfg, name, cfg.ops.backup_keep))
    return 0


def cmd_review(cfg, a) -> int:
    from .ops import review_strategies
    from .store import Store
    for name in cfg.exchanges:
        p = cfg.data_path / f"{name}.sqlite"
        if p.exists():
            print(f"== {name} ==")
            for k, v in review_strategies(Store(p), cfg, time.time(), cfg.ops.review_days, cfg.ops.review_min_trades).items():
                print(f"  {k}: {v}")
    return 0


def cmd_resume_strategy(cfg, a) -> int:
    from .store import Store
    for name in cfg.exchanges:
        p = cfg.data_path / f"{name}.sqlite"
        if p.exists():
            Store(p).delete(f"strategy_off:{a.name}")
    print(f"estratégia {a.name} religada")
    return 0


def cmd_status(cfg, a) -> int:
    from .store import Store
    for name in cfg.exchanges:
        p = cfg.data_path / f"{name}.sqlite"
        if not p.exists():
            continue
        s = Store(p)
        offs = [k for k in ("trend", "meanrev") if s.get(f"strategy_off:{k}")]
        print(f"== {name} ==  halted={s.get('halted')}{'  DESLIGADAS: ' + str(offs) if offs else ''}  capital_inicial={s.get('start_capital')}  pnl_realizado={s.realized_pnl():+.2f}")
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
    for nm in ("portfolio", "walkforward", "validate"):
        q = sub.add_parser(nm)
        q.add_argument("--exchange", default="binance", choices=["binance", "okx"])
        q.add_argument("--symbols", help="BTC/USDT,ETH/USDT (padrão: pares do config)")
        q.add_argument("--days", type=int, default=730); q.add_argument("--csv-dir")
        q.add_argument("--capital", type=float, default=1000.0)
        if nm == "validate":
            q.add_argument("--fast", action="store_true", help="sem walk-forward")
            q.add_argument("--strategy", choices=["trend", "meanrev"], help="valida uma estratégia sozinha")
    sub.add_parser("report"); sub.add_parser("ml-report"); sub.add_parser("backup"); sub.add_parser("review")
    d = sub.add_parser("dashboard"); d.add_argument("--out", default="data/dashboard.html")
    sv = sub.add_parser("serve"); sv.add_argument("--port", type=int, default=8787)
    w = sub.add_parser("why"); w.add_argument("--symbol"); w.add_argument("-n", type=int, default=30)
    rs = sub.add_parser("resume-strategy"); rs.add_argument("name", choices=["trend", "meanrev"])
    mt = sub.add_parser("ml-train")
    mt.add_argument("--strategy", default="trend", choices=["trend", "meanrev"])
    mt.add_argument("--exchange", default="binance", choices=["binance", "okx"])
    mt.add_argument("--symbols"); mt.add_argument("--days", type=int, default=1095); mt.add_argument("--csv-dir")
    st = sub.add_parser("status"); st.add_argument("-n", type=int, default=15)
    sub.add_parser("halt"); sub.add_parser("resume")
    a = ap.parse_args(argv)
    _env()
    try:
        cfg = load_config(a.config)
    except ConfigError as e:
        print(f"Erro de configuração: {e}", file=sys.stderr)
        return 2
    return {"run": cmd_run, "check": cmd_check, "backtest": cmd_backtest, "status": cmd_status, "portfolio": cmd_portfolio, "walkforward": cmd_walkforward,
            "validate": cmd_validate, "report": cmd_report, "ml-train": cmd_ml_train, "ml-report": cmd_ml_report, "dashboard": cmd_dashboard, "serve": cmd_serve,
            "why": cmd_why, "backup": cmd_backup, "review": cmd_review, "resume-strategy": cmd_resume_strategy,
            "halt": cmd_halt, "resume": cmd_resume}[a.cmd](cfg, a)


if __name__ == "__main__":
    raise SystemExit(main())
