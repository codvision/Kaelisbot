"""Estratégia de seguimento de tendência (long-only, spot).

Entrada (no fechamento de um candle):
  * preço acima da EMA de tendência (regime de alta)
  * EMA rápida > EMA lenta (momentum)
  * ADX > mínimo (tendência com força, evita lateralização)
  * fechamento rompe a máxima dos últimos N candles (confirmação)
  * RSI abaixo do teto (não compra topo esticado)
Stop: preço - k*ATR, sobe (trailing) conforme a máxima, nunca desce.
Saída: stop atingido OU fechamento abaixo da EMA lenta (tendência perdida).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import indicators as ind
from .config import StrategyCfg


@dataclass(frozen=True)
class EntrySignal:
    stop: float  # stop calculado sobre o fechamento do sinal
    atr: float
    reason: str


class TrendStrategy:
    def __init__(self, cfg: StrategyCfg):
        self.cfg = cfg

    @property
    def warmup(self) -> int:
        return self.cfg.ema_trend + 50

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.cfg
        out = df.copy()
        out["ema_fast"] = ind.ema(out["close"], c.ema_fast)
        out["ema_slow"] = ind.ema(out["close"], c.ema_slow)
        out["ema_trend"] = ind.ema(out["close"], c.ema_trend)
        out["rsi"] = ind.rsi(out["close"], c.rsi_period)
        out["atr"] = ind.atr(out, c.atr_period)
        out["adx"] = ind.adx(out, c.adx_period)
        out["don_high"] = out["high"].rolling(c.breakout).max().shift(1)
        return out

    def entry_mask(self, d: pd.DataFrame) -> pd.Series:
        """Versão vetorizada de entry() (mesma regra) para backtests rápidos."""
        c = self.cfg
        m = ((d["close"] > d["ema_trend"]) & (d["ema_fast"] > d["ema_slow"]) & (d["adx"] >= c.adx_min)
             & (d["close"] > d["don_high"]) & (d["rsi"] <= c.rsi_max))
        return m.fillna(False) & d[["ema_trend", "ema_slow", "adx", "atr", "don_high", "rsi"]].notna().all(axis=1)

    def entry(self, row: pd.Series) -> EntrySignal | None:
        c = self.cfg
        needed = ("ema_trend", "ema_slow", "adx", "atr", "don_high", "rsi")
        if any(pd.isna(row[k]) for k in needed):
            return None
        ok = (
            row["close"] > row["ema_trend"]
            and row["ema_fast"] > row["ema_slow"]
            and row["adx"] >= c.adx_min
            and row["close"] > row["don_high"]
            and row["rsi"] <= c.rsi_max
        )
        if not ok:
            return None
        return EntrySignal(
            stop=float(row["close"] - c.atr_stop_mult * row["atr"]),
            atr=float(row["atr"]),
            reason=f"breakout adx={row['adx']:.0f} rsi={row['rsi']:.0f}",
        )

    def trend_lost(self, row: pd.Series) -> bool:
        return bool(row["close"] < row["ema_slow"])

    def trail(self, prev_stop: float, highest: float, atr: float) -> float:
        """Stop só sobe."""
        return max(prev_stop, highest - self.cfg.atr_stop_mult * atr)
