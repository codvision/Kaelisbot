"""Backtest de PORTFÓLIO com as mesmas regras do modo real (sizing por risco, teto de posições e de exposição,
cooldown pós-perda, perda diária e drawdown). Sem look-ahead: sinal no fechamento, execução na abertura do
candle seguinte; stop avaliado intra-candle pela mínima (gap executa ao pior preço)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import adaptive as ad
from .config import Config, MeanRevCfg, StrategyCfg
from .risk import RiskManager
from .strategy import MeanReversionStrategy, TrendStrategy

MS_DAY = 86_400_000


@dataclass
class BtResult:
    trades: list[dict] = field(default_factory=list)
    equity: pd.Series | None = None
    times: np.ndarray | None = None
    halted: bool = False

    def summary(self, initial: float, bars_per_year: float = 24 * 365) -> dict:
        return metrics(self, initial, bars_per_year)


@dataclass
class Prepared:
    """Séries de um par já com indicadores, em numpy (rápido para o laço)."""
    ts: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    atr: np.ndarray
    ema_slow: np.ndarray
    sig: np.ndarray
    index: dict
    ema_t: np.ndarray = None
    vol: np.ndarray = None
    vol_s: np.ndarray = None
    lr: np.ndarray = None
    sigs: dict = field(default_factory=dict)    # estratégia -> máscara de entrada
    exits: dict = field(default_factory=dict)   # estratégia -> máscara de saída por regra
    atrs: dict = field(default_factory=dict)    # estratégia -> ATR próprio


def prepare_symbol(df: pd.DataFrame, scfg: StrategyCfg, tf_seconds: int = 3600, mr: MeanRevCfg | None = None) -> Prepared:
    st = TrendStrategy(scfg)
    d = st.prepare(df).reset_index(drop=True)
    ts = d["ts"].to_numpy(dtype="int64")
    bpy = ad.bars_per_year(tf_seconds)
    pr = Prepared(ts, d["open"].to_numpy(float), d["high"].to_numpy(float), d["low"].to_numpy(float),
                  d["close"].to_numpy(float), d["atr"].to_numpy(float), d["ema_slow"].to_numpy(float),
                  st.entry_mask(d).to_numpy(bool), {int(t): i for i, t in enumerate(ts)},
                  d["ema_trend"].to_numpy(float), ad.vol_series(d["close"], ad.VOL_WIN, bpy).to_numpy(float),
                  ad.vol_series(d["close"], ad.VOL_SHORT, bpy).to_numpy(float),
                  np.log(d["close"]).diff().fillna(0.0).to_numpy(float),
                  sigs={"trend": st.entry_mask(d).to_numpy(bool)}, exits={"trend": st.exit_mask(d).to_numpy(bool)},
                  atrs={"trend": d["atr"].to_numpy(float)})
    return _with_mr(pr, df, mr) if mr is not None else pr


def prepare_all(dfs: dict, cfg: Config, scfg: StrategyCfg | None = None) -> dict:
    mr = cfg.meanrev if "meanrev" in cfg.enabled_strategies else None
    return {sym: prepare_symbol(df, scfg or cfg.strategy, mr=mr) for sym, df in dfs.items()}


def _with_mr(pr: "Prepared", df: pd.DataFrame, mr: MeanRevCfg) -> "Prepared":
    ms = MeanReversionStrategy(mr)
    d = ms.prepare(df).reset_index(drop=True)
    pr.sigs["meanrev"] = ms.entry_mask(d).to_numpy(bool)
    pr.exits["meanrev"] = ms.exit_mask(d).fillna(False).to_numpy(bool)
    pr.atrs["meanrev"] = d["atr"].to_numpy(float)
    return pr


def metrics(res: BtResult, initial: float, bars_per_year: float = 24 * 365) -> dict:
    eq = res.equity if res.equity is not None and len(res.equity) else pd.Series([initial])
    pnl = np.array([t["pnl"] for t in res.trades], dtype=float)
    rets = np.array([t["ret_pct"] for t in res.trades], dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    peak = eq.cummax()
    dd_series = (peak - eq) / peak
    r = eq.pct_change().dropna()
    sharpe = float(r.mean() / r.std() * np.sqrt(bars_per_year)) if len(r) > 2 and r.std() > 0 else 0.0
    total = eq.iloc[-1] / initial - 1
    years = max(len(eq) / bars_per_year, 1e-9)
    cagr = ((1 + total) ** (1 / years) - 1) * 100 if total > -1 else -100.0
    maxdd = float(dd_series.max() * 100)
    return {
        "trades": int(len(pnl)),
        "retorno_%": round(total * 100, 2),
        "cagr_%": round(cagr, 2),
        "max_drawdown_%": round(maxdd, 2),
        "calmar": round(cagr / maxdd, 2) if maxdd > 0 else 0.0,
        "win_rate_%": round(len(wins) / len(pnl) * 100, 1) if len(pnl) else 0.0,
        "expectativa_%/trade": round(float(rets.mean()), 3) if len(rets) else 0.0,
        "payoff": round(float(wins.mean() / abs(losses.mean())), 2) if len(wins) and len(losses) and losses.mean() != 0 else 0.0,
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 2) if len(losses) and losses.sum() != 0 else (float("inf") if len(wins) else 0.0),
        "tempo_em_drawdown_%": round(float((dd_series > 0.0001).mean() * 100), 1),
        "sharpe_aprox": round(sharpe, 2),
    }


def run_portfolio(prep: dict[str, Prepared], cfg: Config, initial: float = 1000.0,
                  start_ts: int | None = None, end_ts: int | None = None) -> BtResult:
    rm = RiskManager(cfg.risk, cfg.costs)
    r = cfg.risk
    enabled = [n for n in cfg.enabled_strategies if all(n in p.sigs for p in prep.values())]
    stop_mult = {"trend": cfg.strategy.atr_stop_mult, "meanrev": cfg.meanrev.atr_stop_mult}
    max_hold = {"trend": 0, "meanrev": cfg.meanrev.max_hold_bars}
    fee, slip = cfg.costs.fee_pct / 100, cfg.costs.slippage_pct / 100
    timeline = np.unique(np.concatenate([p.ts for p in prep.values()]))
    if start_ts is not None:
        timeline = timeline[timeline >= start_ts]
    if end_ts is not None:
        timeline = timeline[timeline < end_ts]

    cash, peak, halted = initial, initial, False
    pos: dict[str, dict] = {}
    pending: dict[str, tuple] = {}      # sym -> (estratégia, atr do sinal) — executa no próximo candle
    last_close: dict[str, float] = {}
    last_loss: dict[str, int] = {}
    day, day_equity = None, initial
    ref_sym = r.reference_symbol if r.reference_symbol in prep else next(iter(prep))
    ref = {"vol": float("nan"), "vol_s": float("nan"), "close": float("nan"), "ema": float("nan")}
    last_idx: dict[str, int] = {}
    res = BtResult()
    eq_curve = []

    def equity() -> float:
        return cash + sum(p["amount"] * last_close.get(s, p["entry"]) for s, p in pos.items())

    def close(sym: str, px: float, t: int, i: int, reason: str) -> None:
        nonlocal cash
        p = pos.pop(sym)
        proceeds = p["amount"] * px * (1 - fee)
        cash += proceeds
        pnl = proceeds - p["cost"]
        if pnl < 0:
            last_loss[sym] = t
        res.trades.append({"sym": sym, "ts_in": p["t"], "ts_out": t, "i_in": p["i"], "i_out": i, "pnl": pnl,
                           "ret_pct": (proceeds / p["cost"] - 1) * 100, "eq_ret": pnl / p["eq"], "reason": reason, "strat": p["strat"]})

    for t in timeline:
        t = int(t)
        d = t // MS_DAY
        if d != day:
            day, day_equity = d, equity()
        # 1) entradas pendentes na abertura
        for sym, (strat, atr) in list(pending.items()):
            pr = prep[sym]
            i = pr.index.get(t)
            if i is None:
                continue
            del pending[sym]
            if halted or sym in pos or len(pos) >= r.max_open_positions:
                continue
            if t - last_loss.get(sym, -10**15) < r.cooldown_minutes * 60_000:
                continue
            eq_now = equity()
            if (day_equity - eq_now) / day_equity * 100 >= r.max_daily_loss_pct:
                continue
            if ad.vol_spike(ref["vol_s"], ref["vol"], r):
                continue
            pnls = [x["pnl"] for x in res.trades]
            own = [x["pnl"] for x in res.trades if x["strat"] == strat][-50:]
            rmult = (ad.vol_mult(ref["vol"], r) * ad.regime_mult(ref["close"], ref["ema"], r)
                     * ad.streak_mult(pnls, r) * ad.kelly_mult(pnls, r) * ad.strategy_weight(strat, own, r))
            me = prep[sym].lr[max(0, last_idx[sym] - ad.CORR_WIN + 1): last_idx[sym] + 1]
            cluster = 0.0
            for s2, p2 in pos.items():
                other = prep[s2].lr[max(0, last_idx[s2] - ad.CORR_WIN + 1): last_idx[s2] + 1]
                if ad.corr(me, other) >= r.corr_threshold:
                    cluster += max(0.0, (p2["entry"] - p2["stop"]) * p2["amount"]) / eq_now * 100
            px = pr.o[i] * (1 + slip)
            stop = px - stop_mult[strat] * atr
            invested = sum(p["cost"] for p in pos.values())
            amt, _ = rm.position_size(eq_now, cash, px, stop, invested, risk_mult=rmult, cluster_risk_pct=cluster)
            if amt > 0:
                cost = amt * px
                cash -= cost
                pos[sym] = {"amount": amt * (1 - fee), "cost": cost, "entry": px, "stop": stop, "high": px,
                            "atr": atr, "t": t, "i": i, "eq": eq_now, "strat": strat}
        # 2) gestão das posições + 3) novos sinais
        for sym, pr in prep.items():
            i = pr.index.get(t)
            if i is None:
                continue
            p = pos.get(sym)
            if p:
                if pr.l[i] <= p["stop"]:
                    close(sym, min(pr.o[i], p["stop"]) * (1 - slip), t, i, "stop")
                else:
                    p["high"] = max(p["high"], pr.h[i])
                    st_ = p["strat"]
                    if st_ == "trend":   # só a tendência usa stop móvel; reversão usa stop fixo
                        a = pr.atrs[st_][i] if not np.isnan(pr.atrs[st_][i]) else p["atr"]
                        p["stop"] = max(p["stop"], p["high"] - stop_mult[st_] * a)
                    if pr.exits[st_][i]:
                        close(sym, pr.c[i] * (1 - slip), t, i, "trend_lost" if st_ == "trend" else "target")
                    elif max_hold[st_] and i - p["i"] >= max_hold[st_]:
                        close(sym, pr.c[i] * (1 - slip), t, i, "time")
            elif not halted:
                for name in enabled:
                    if pr.sigs[name][i]:
                        pending[sym] = (name, float(pr.atrs[name][i]))
                        break
            last_close[sym] = pr.c[i]
            last_idx[sym] = i
            if sym == ref_sym:
                ref.update(vol=pr.vol[i], vol_s=pr.vol_s[i], close=pr.c[i], ema=pr.ema_t[i])
        # 4) disjuntor de drawdown
        eq_now = equity()
        peak = max(peak, eq_now)
        if not halted and (peak - eq_now) / peak * 100 >= r.max_drawdown_pct:
            halted = True
            res.halted = True
            if r.flatten_on_halt:
                for sym in list(pos):
                    close(sym, last_close[sym] * (1 - slip), t, prep[sym].index.get(t, -1), "halt")
                eq_now = equity()
        eq_curve.append(eq_now)
    res.equity = pd.Series(eq_curve)
    res.times = timeline
    return res


def run_backtest(df: pd.DataFrame, cfg: Config, initial: float = 1000.0) -> BtResult:
    """Um par só (atalho)."""
    return run_portfolio({"X": prepare_symbol(df, cfg.strategy, mr=cfg.meanrev)}, cfg, initial)


# ---------------- Monte Carlo ----------------
def monte_carlo(trades: list[dict], n: int = 2000, seed: int = 7, max_dd_limit: float = 12.0) -> dict:
    """Reamostra a ORDEM e a composição dos trades (bootstrap) para estimar o pior drawdown plausível."""
    if len(trades) < 5:
        return {"erro": "poucos trades para Monte Carlo"}
    rets = np.array([t["eq_ret"] for t in trades], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(rets, size=(n, len(rets)), replace=True)
    curves = np.cumprod(1 + draws, axis=1)
    peaks = np.maximum.accumulate(np.concatenate([np.ones((n, 1)), curves], axis=1), axis=1)[:, 1:]
    dd = ((peaks - curves) / peaks).max(axis=1) * 100
    final = (curves[:, -1] - 1) * 100
    return {"retorno_p5_%": round(float(np.percentile(final, 5)), 1), "retorno_p50_%": round(float(np.percentile(final, 50)), 1),
            "retorno_p95_%": round(float(np.percentile(final, 95)), 1),
            "drawdown_p50_%": round(float(np.percentile(dd, 50)), 1), "drawdown_p95_%": round(float(np.percentile(dd, 95)), 1),
            "prob_perda_%": round(float((final < 0).mean() * 100), 1),
            "prob_dd>limite_%": round(float((dd >= max_dd_limit).mean() * 100), 1)}


# ---------------- Walk-forward ----------------
DEFAULT_GRID = {"adx_min": [18.0, 22.0, 26.0], "atr_stop_mult": [2.0, 2.5, 3.5], "breakout": [20, 40]}


def _grid(grid: dict) -> list[dict]:
    combos = [{}]
    for k, vals in grid.items():
        combos = [{**c, k: v} for c in combos for v in vals]
    return combos


def walk_forward(dfs: dict[str, pd.DataFrame], cfg: Config, grid: dict | None = None, train_bars: int = 24 * 180,
                 test_bars: int = 24 * 60, initial: float = 1000.0, min_trades: int = 8) -> dict:
    """Otimiza na janela de treino, aplica na janela seguinte (nunca vista) e encadeia os resultados fora da amostra."""
    combos = _grid(grid or DEFAULT_GRID)
    cache: dict[tuple, dict[str, Prepared]] = {}

    def prepared(params: dict) -> dict[str, Prepared]:
        key = tuple(sorted(params.items()))
        if key not in cache:
            sc = dataclasses.replace(cfg.strategy, **params)
            cache[key] = prepare_all(dfs, cfg, sc)
        return cache[key]

    all_ts = np.unique(np.concatenate([df["ts"].to_numpy("int64") for df in dfs.values()]))
    warm = max(250, cfg.strategy.ema_trend + 50)
    start = warm
    windows, oos_trades, oos_rets = [], [], []
    while start + train_bars + test_bars <= len(all_ts):
        t0, t1, t2 = all_ts[start], all_ts[start + train_bars], all_ts[start + train_bars + test_bars - 1] + 1
        best, best_score = None, -1e18
        for params in combos:
            c2 = dataclasses.replace(cfg, strategy=dataclasses.replace(cfg.strategy, **params))
            m = run_portfolio(prepared(params), c2, initial, int(t0), int(t1))
            sm = m.summary(initial)
            if sm["trades"] < min_trades:
                continue
            score = sm["retorno_%"] / max(sm["max_drawdown_%"], 2.0)
            if score > best_score:
                best, best_score = (params, sm), score
        if best is None:
            best = ({}, None)
        params = best[0]
        c2 = dataclasses.replace(cfg, strategy=dataclasses.replace(cfg.strategy, **params))
        oos = run_portfolio(prepared(params), c2, initial, int(t1), int(t2))
        osm = oos.summary(initial)
        windows.append({"treino": best[1]["retorno_%"] if best[1] else None, "params": params,
                        "oos_retorno_%": osm["retorno_%"], "oos_dd_%": osm["max_drawdown_%"], "oos_trades": osm["trades"]})
        oos_trades += oos.trades
        oos_rets.append(osm["retorno_%"] / 100)
        start += test_bars
    chained = float(np.prod([1 + r for r in oos_rets]) - 1) * 100 if oos_rets else 0.0
    from collections import Counter
    common = Counter(tuple(sorted(w["params"].items())) for w in windows).most_common(1)
    stable = common[0][1] / len(windows) * 100 if windows else 0.0
    is_avg = np.mean([w["treino"] for w in windows if w["treino"] is not None]) if windows else 0.0
    oos_avg = np.mean([w["oos_retorno_%"] for w in windows]) if windows else 0.0
    return {"windows": windows, "oos_encadeado_%": round(chained, 2), "oos_trades": len(oos_trades),
            "oos_janelas_positivas_%": round(float(np.mean([w["oos_retorno_%"] > 0 for w in windows]) * 100), 1) if windows else 0.0,
            "estabilidade_params_%": round(stable, 1),
            "eficiencia_oos/is": round(float(oos_avg / is_avg), 2) if is_avg else 0.0,
            "trades": oos_trades}


# ---------------- Critérios de promoção ----------------
def validate(dfs: dict[str, pd.DataFrame], cfg: Config, initial: float = 1000.0, walk: bool = True,
             strategy: str | None = None) -> dict:
    """Roda os critérios do ROADMAP (Fase 1) e devolve PASS/FAIL por critério. `strategy` valida UMA estratégia sozinha
    (Fase 4: cada estratégia precisa passar sozinha antes de entrar no conjunto)."""
    if strategy:
        cfg = dataclasses.replace(cfg, enabled_strategies=[strategy])
    prep = prepare_all(dfs, cfg)
    base = run_portfolio(prep, cfg, initial)
    sm = base.summary(initial)
    harsh_cfg = dataclasses.replace(cfg, costs=dataclasses.replace(cfg.costs, fee_pct=cfg.costs.fee_pct * 2,
                                                                  slippage_pct=cfg.costs.slippage_pct * 2))
    harsh = run_portfolio(prep, harsh_cfg, initial).summary(initial)
    mc = monte_carlo(base.trades, max_dd_limit=cfg.risk.max_drawdown_pct)
    checks = [
        ("amostra mínima (>= 30 trades)", sm["trades"] >= 30, f"{sm['trades']} trades"),
        ("expectativa > 0 após custos", sm["expectativa_%/trade"] > 0, f"{sm['expectativa_%/trade']}%/trade"),
        ("expectativa > 0 com custos 2x", harsh["expectativa_%/trade"] > 0, f"{harsh['expectativa_%/trade']}%/trade"),
        ("drawdown do backtest < limite", sm["max_drawdown_%"] < cfg.risk.max_drawdown_pct, f"{sm['max_drawdown_%']}%"),
    ]
    if "drawdown_p95_%" in mc:
        checks.append(("Monte Carlo: DD p95 < limite", mc["drawdown_p95_%"] < cfg.risk.max_drawdown_pct, f"{mc['drawdown_p95_%']}%"))
    wf = None
    if walk:
        wf = walk_forward(dfs, cfg, initial=initial)
        if not wf["windows"]:
            checks.append(("walk-forward: dados suficientes (>= ~8 meses de candles)", False, "nenhuma janela completa; use --days maior"))
        else:
            checks += [("walk-forward: retorno OOS > 0", wf["oos_encadeado_%"] > 0, f"{wf['oos_encadeado_%']}%"),
                       ("walk-forward: >= 50% janelas positivas", wf["oos_janelas_positivas_%"] >= 50, f"{wf['oos_janelas_positivas_%']}%")]
    return {"summary": sm, "custos_2x": harsh, "monte_carlo": mc, "walk_forward": wf,
            "checks": checks, "aprovado": all(ok for _, ok, _ in checks)}


def fetch_history(ex, symbol: str, timeframe: str, days: int) -> pd.DataFrame:
    """Baixa histórico paginado via API pública (não precisa de chave)."""
    from .exchange import tf_seconds, to_df

    step = tf_seconds(timeframe) * 1000
    since = int(ex.client.milliseconds()) - days * 86400 * 1000
    rows: list[list[float]] = []
    while True:
        batch = ex._retry(ex.client.fetch_ohlcv, symbol, timeframe, since, 300)
        if not batch:
            break
        rows += batch
        nxt = batch[-1][0] + step
        if nxt <= since or len(batch) < 2:
            break
        since = nxt
        if since >= ex.client.milliseconds():
            break
    return to_df(rows)
