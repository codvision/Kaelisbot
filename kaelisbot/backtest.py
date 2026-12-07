"""Backtest com a MESMA estratégia/risco do modo real. Sem look-ahead: sinal no fechamento,
execução na abertura do candle seguinte; stop avaliado intra-candle pela mínima."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .risk import RiskManager
from .strategy import TrendStrategy


@dataclass
class BtResult:
    trades: list[dict] = field(default_factory=list)
    equity: pd.Series | None = None

    def summary(self, initial: float) -> dict:
        eq = self.equity if self.equity is not None else pd.Series([initial])
        pnl = [t["pnl"] for t in self.trades]
        wins, losses = [p for p in pnl if p > 0], [p for p in pnl if p <= 0]
        dd = ((eq.cummax() - eq) / eq.cummax()).max() * 100 if len(eq) else 0.0
        rets = eq.pct_change().dropna()
        sharpe = float(rets.mean() / rets.std() * np.sqrt(24 * 365)) if len(rets) > 2 and rets.std() > 0 else 0.0
        return {
            "trades": len(pnl),
            "retorno_%": round((eq.iloc[-1] / initial - 1) * 100, 2),
            "max_drawdown_%": round(float(dd), 2),
            "win_rate_%": round(len(wins) / len(pnl) * 100, 1) if pnl else 0.0,
            "profit_factor": round(sum(wins) / abs(sum(losses)), 2) if losses and sum(losses) != 0 else float("inf") if wins else 0.0,
            "sharpe_aprox": round(sharpe, 2),
        }


def run_backtest(df: pd.DataFrame, cfg: Config, initial: float = 1000.0) -> BtResult:
    st, rm = TrendStrategy(cfg.strategy), RiskManager(cfg.risk, cfg.costs)
    d = st.prepare(df).reset_index(drop=True)
    fee, slip = cfg.costs.fee_pct / 100, cfg.costs.slippage_pct / 100
    cash, pos = initial, None
    pending: tuple | None = None  # sinal gerado no candle anterior
    eq, res = [], BtResult()
    for i in range(len(d)):
        row = d.iloc[i]
        # 1) executa entrada pendente na abertura
        if pending and pos is None:
            sig = pending
            px = row["open"] * (1 + slip)
            stop = px - cfg.strategy.atr_stop_mult * sig.atr
            equity_now = cash
            amt, _ = rm.position_size(equity_now, cash, px, stop)
            if amt > 0:
                cost = amt * px
                net = amt * (1 - fee)
                cash -= cost
                pos = {"amount": net, "cost": cost, "entry": px, "stop": stop, "high": px, "atr": sig.atr, "i": i}
        pending = None
        # 2) gerencia posição dentro do candle
        if pos:
            if row["low"] <= pos["stop"]:
                exit_px = min(row["open"], pos["stop"]) * (1 - slip)
                reason = "stop"
            else:
                exit_px = None
            if exit_px is None:
                pos["high"] = max(pos["high"], row["high"])
                pos["stop"] = st.trail(pos["stop"], pos["high"], float(row["atr"]) if not pd.isna(row["atr"]) else pos["atr"])
                if st.trend_lost(row):
                    exit_px, reason = row["close"] * (1 - slip), "trend_lost"
            if exit_px is not None:
                gross = pos["amount"] * exit_px
                proceeds = gross * (1 - fee)
                cash += proceeds
                res.trades.append({"i_in": pos["i"], "i_out": i, "pnl": proceeds - pos["cost"], "reason": reason,
                                   "ret_%": (proceeds / pos["cost"] - 1) * 100})
                pos = None
        # 3) sinal no fechamento (executa no próximo candle)
        if pos is None:
            pending = st.entry(row)
        mark = cash + (pos["amount"] * row["close"] if pos else 0.0)
        eq.append(mark)
    res.equity = pd.Series(eq)
    return res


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
