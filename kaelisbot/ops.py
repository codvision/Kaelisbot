"""Operação: relatórios diários/semanais, backup, revisão de desempenho, baseline, snapshot de config,
log JSON e painel (HTML estático, somente leitura)."""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np

from .config import Config
from .risk import utc_day
from .store import Store

log = logging.getLogger("kaelisbot.ops")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"ts": dt.datetime.fromtimestamp(record.created, dt.timezone.utc).isoformat(), "level": record.levelname,
             "logger": record.name, "msg": record.getMessage()}
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, ensure_ascii=False)


# ---------------- estatísticas ----------------
def sell_rows(store: Store, since_ts: float = 0.0, strategy: str | None = None) -> list[tuple]:
    q, a = "SELECT ts,symbol,amount,price,fee,pnl,strategy FROM trades WHERE side='sell' AND ts>=?", [since_ts]
    if strategy:
        q, a = q + " AND strategy=?", a + [strategy]
    with store.lock:
        return store.db.execute(q + " ORDER BY id", a).fetchall()


def realized_returns(store: Store, strategy: str | None = None, since_ts: float = 0.0) -> list[float]:
    out = []
    for _, _, amount, price, fee, pnl, _ in sell_rows(store, since_ts, strategy):
        cost = amount * price - fee - pnl
        if cost > 0:
            out.append(pnl / cost * 100)
    return out


def summary_text(store: Store, name: str, quote: str, now: float, days: int, label: str) -> str:
    rows = sell_rows(store, now - days * 86400)
    pnl = sum(r[5] for r in rows)
    wins = sum(1 for r in rows if r[5] > 0)
    peak, start = store.get("peak"), store.get("start_capital") or 0.0
    eq = start + store.realized_pnl()
    dd = (peak - eq) / peak * 100 if peak else 0.0
    slip = [x[2] for x in store.get("slip", [])]
    lat = store.get("tick_ms", [])
    return (f"📊 {label} {name}: {len(rows)} trades, pnl {pnl:+.2f} {quote}, acerto {wins / len(rows) * 100:.0f}%" if rows
            else f"📊 {label} {name}: sem trades") + (
        f" | capital≈{eq:.2f} {quote} (DD {dd:.1f}%)" +
        (f" | slippage médio {np.mean(slip):.1f} bps" if slip else "") +
        (f" | ciclo p95 {np.percentile(lat, 95):.0f} ms" if lat else "") +
        f" | posições abertas: {len(store.positions())}" + (f" | ⛔ {store.get('halted')}" if store.get("halted") else ""))


# ---------------- baseline e revisão ----------------
def baseline_path(cfg: Config) -> Path:
    return cfg.data_path / "baseline.json"


def save_baseline(cfg: Config, strategy: str, summary: dict) -> None:
    p = baseline_path(cfg)
    d = json.loads(p.read_text()) if p.exists() else {}
    d[strategy] = {"expectativa_%/trade": summary["expectativa_%/trade"], "win_rate_%": summary["win_rate_%"],
                   "max_drawdown_%": summary["max_drawdown_%"], "saved_at": time.time()}
    p.write_text(json.dumps(d, indent=2))


def review_strategies(store: Store, cfg: Config, now: float, days: int = 90, min_trades: int = 20) -> dict:
    """Compara expectativa REAL dos últimos `days` com a do backtest aprovado. Fora do intervalo previsto -> desliga."""
    p = baseline_path(cfg)
    base = json.loads(p.read_text()) if p.exists() else {}
    out = {}
    for strat in cfg.enabled_strategies:
        r = realized_returns(store, strat, now - days * 86400)
        if strat not in base:
            out[strat] = {"veredito": "sem_baseline", "n": len(r)}
        elif len(r) < min_trades:
            out[strat] = {"veredito": "amostra_pequena", "n": len(r)}
        else:
            mean, se = float(np.mean(r)), float(np.std(r, ddof=1) / np.sqrt(len(r)))
            exp = base[strat]["expectativa_%/trade"]
            below = mean < exp - 2 * se
            v = "desligar" if below and mean < 0 else "alerta" if below else "ok"
            out[strat] = {"veredito": v, "n": len(r), "real_%": round(mean, 3), "esperado_%": exp, "se": round(se, 3)}
    return out


# ---------------- rotinas diárias ----------------
def backup_rotate(store: Store, cfg: Config, name: str, keep: int = 14) -> Path:
    d = cfg.data_path / "backups"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / f"{name}_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.sqlite"
    store.backup_to(dst)
    for old in sorted(d.glob(f"{name}_*.sqlite"))[:-keep]:
        old.unlink(missing_ok=True)
    return dst


def daily_tasks(engine, now: float) -> None:
    """Chamado pelo Engine na virada do dia UTC: relatório, backup e (dia 1) revisão de desempenho."""
    cfg, store, name = engine.cfg, engine.store, engine.name
    o = cfg.ops
    today = utc_day(now)
    last = store.get("ops_day")
    store.set("ops_day", today)
    if last is None or last == today:
        return
    quote = engine.xcfg.quote
    try:
        if o.daily_report:
            engine.notify.send(summary_text(store, name, quote, now, 1, "Diário"))
            if dt.datetime.fromtimestamp(now, dt.timezone.utc).weekday() == 0:
                engine.notify.send(summary_text(store, name, quote, now, 7, "Semanal"))
        backup_rotate(store, cfg, name, o.backup_keep)
        if today.endswith("-01"):
            for strat, v in review_strategies(store, cfg, now, o.review_days, o.review_min_trades).items():
                if v["veredito"] in ("alerta", "desligar"):
                    engine.notify.send(f"🔎 Revisão mensal {name}/{strat}: {v}")
                if v["veredito"] == "desligar" and o.auto_disable:
                    store.set(f"strategy_off:{strat}", f"revisão {today}: expectativa real {v['real_%']}% vs {v['esperado_%']}%")
                    engine.notify.send(f"⛔ Estratégia {strat} DESLIGADA em {name} (fora do intervalo previsto). `resume-strategy {strat}` para religar.")
    except Exception as e:  # noqa: BLE001
        log.error("%s: rotina diária falhou: %s", name, e)


# ---------------- config ----------------
def snapshot_config(path: Path, cfg: Config) -> str:
    """Guarda cópia versionada do config.yaml a cada mudança (sem segredos: eles ficam no .env)."""
    text = path.read_text()
    h = hashlib.sha256(text.encode()).hexdigest()[:8]
    d = cfg.data_path / "config_history"
    d.mkdir(parents=True, exist_ok=True)
    latest = d / "LATEST"
    if not latest.exists() or latest.read_text() != h:
        shutil.copy(path, d / f"{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{h}.yaml")
        latest.write_text(h)
        log.info("config alterada (hash %s); cópia guardada em %s", h, d)
    return h


# ---------------- painel ----------------
def _svg_line(vals: list[float], w: int = 640, h: int = 140, color: str = "#2563eb") -> str:
    if len(vals) < 2:
        return "<em>sem dados ainda</em>"
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    pts = " ".join(f"{i / (len(vals) - 1) * w:.1f},{h - (v - lo) / span * (h - 10) - 5:.1f}" for i, v in enumerate(vals))
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="gráfico">'
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/></svg>'
            f'<div class="m">mín {lo:.2f} · máx {hi:.2f} · último {vals[-1]:.2f}</div>')


def render_dashboard(cfg: Config) -> str:
    from .ml.runtime import MLRuntime  # import tardio: ML é opcional
    esc = html.escape
    parts = []
    for name in cfg.exchanges:
        p = cfg.data_path / f"{name}.sqlite"
        if not p.exists():
            continue
        s = Store(p)
        with s.lock:
            eq = [r[0] for r in s.db.execute("SELECT equity FROM equity ORDER BY ts DESC LIMIT 1500").fetchall()][::-1]
        dd = [(peak_i - e) / peak_i * 100 for peak_i, e in zip(np.maximum.accumulate(eq), eq)] if eq else []
        slip = [x[2] for x in s.get("slip", [])]
        lat = s.get("tick_ms", [])
        rows = lambda items: "".join(f"<tr>{''.join(f'<td>{esc(str(c))}</td>' for c in r)}</tr>" for r in items)
        pos = [(sy, f"{x.amount:.6g}", f"{x.entry_price:.6g}", f"{x.stop:.6g}", x.strategy) for sy, x in s.positions().items()]
        trades = [(time.strftime("%m-%d %H:%M", time.gmtime(t[0])), t[1], t[2], f"{t[4]:.6g}", f"{t[6]:+.2f}", t[7]) for t in s.trades(15)]
        decs = [(time.strftime("%m-%d %H:%M", time.gmtime(d[0])), d[1], d[2], d[3], d[4]) for d in s.decisions(15)]
        ml = {k: v for k, v in MLRuntime(cfg, s, "trend").report().items()} if cfg.ml.mode != "off" else {}
        flag = f' <span class="bad">TRAVADO: {esc(str(s.get("halted")))}</span>' if s.get("halted") else ""
        parts.append(f"""<section><h2>{esc(name)}{flag}</h2>
<div class="grid"><div><h3>Capital</h3>{_svg_line(eq)}</div><div><h3>Drawdown (%)</h3>{_svg_line(dd, color="#dc2626")}</div></div>
<p class="m">PnL realizado {s.realized_pnl():+.2f} · slippage médio {np.mean(slip) if slip else 0:.1f} bps ·
latência do ciclo p50 {np.percentile(lat, 50) if lat else 0:.0f} ms / p95 {np.percentile(lat, 95) if lat else 0:.0f} ms</p>
<h3>Posições abertas</h3><table><tr><th>par</th><th>qtd</th><th>entrada</th><th>stop</th><th>estratégia</th></tr>{rows(pos) or '<tr><td colspan=5>nenhuma</td></tr>'}</table>
<h3>Últimos trades</h3><table><tr><th>quando</th><th>par</th><th>lado</th><th>preço</th><th>pnl</th><th>motivo</th></tr>{rows(trades)}</table>
<h3>Últimas decisões (por quê)</h3><table><tr><th>quando</th><th>par</th><th>estratégia</th><th>ação</th><th>motivo</th></tr>{rows(decs)}</table>
{('<h3>ML</h3><pre>' + esc(json.dumps(ml, indent=1, default=str)) + '</pre>') if ml else ''}</section>""")
    body = "".join(parts) or "<p>Nenhum dado ainda. Rode o bot primeiro.</p>"
    return f"""<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>Kaelisbot</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{{font:14px system-ui,sans-serif;margin:1.5rem auto;max-width:980px;padding:0 1rem;color:#111}}
h1{{margin:0}}h2{{border-bottom:1px solid #ddd;padding-bottom:.3rem;margin-top:2rem}}h3{{margin:1rem 0 .3rem;font-size:.95rem}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #eee;padding:.25rem .5rem;text-align:left}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:1rem}}.m{{color:#555;font-size:.85rem}}.bad{{color:#dc2626}}
pre{{background:#f6f6f6;padding:.5rem;overflow:auto}}@media(max-width:700px){{.grid{{grid-template-columns:1fr}}}}</style>
<h1>Kaelisbot · modo {esc(cfg.mode)}</h1><p class="m">Atualizado {time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())} UTC · somente leitura</p>{body}</html>"""
