"""Relatório do desempenho REAL (paper/live) para comparar com o backtest."""
from __future__ import annotations

import numpy as np

from .store import Store


def realized_report(store: Store) -> dict:
    sells = [t for t in store.trades(100000) if t[2] == "sell"]
    rets, pnls = [], []
    for ts, sym, side, amount, price, fee, pnl, reason in sells:
        cost = amount * price - fee - pnl
        if cost > 0:
            rets.append(pnl / cost * 100)
        pnls.append(pnl)
    slip = store.get("slip", [])
    buys = [x[2] for x in slip if x[1] == "buy"]
    sell_s = [x[2] for x in slip if x[1] == "sell"]
    pnls_a = np.array(pnls)
    return {
        "trades": len(pnls),
        "pnl_total": round(float(pnls_a.sum()), 2) if len(pnls) else 0.0,
        "win_rate_%": round(float((pnls_a > 0).mean() * 100), 1) if len(pnls) else 0.0,
        "expectativa_%/trade": round(float(np.mean(rets)), 3) if rets else 0.0,
        "slippage_compra_bps": round(float(np.mean(buys)), 1) if buys else None,
        "slippage_venda_bps": round(float(np.mean(sell_s)), 1) if sell_s else None,
    }


def compare(realized: dict, backtest: dict, expect_tol_pct: float = 0.5, slip_assumed_bps: float = 5.0) -> list[str]:
    """Lista de alertas quando o real diverge do esperado (indício de bug ou custo subestimado)."""
    alerts = []
    if realized["trades"] >= 10:
        gap = backtest["expectativa_%/trade"] - realized["expectativa_%/trade"]
        if gap > expect_tol_pct:
            alerts.append(f"expectativa real {realized['expectativa_%/trade']}%/trade está {gap:.2f} pp abaixo do backtest")
    for k in ("slippage_compra_bps", "slippage_venda_bps"):
        v = realized.get(k)
        if v is not None and v > slip_assumed_bps * 2:
            alerts.append(f"{k}={v} bps, mais que o dobro do assumido ({slip_assumed_bps} bps)")
    return alerts
