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
from .config import MeanRevCfg, StrategyCfg


@dataclass(frozen=True)
class EntrySignal:
    stop: float  # stop calculado sobre o fechamento do sinal
    atr: float
    reason: str
    strategy: str = "trend"


class TrendStrategy:
    name = "trend"

    def __init__(self, cfg: StrategyCfg):
        self.cfg = cfg

    @property
    def stop_mult(self) -> float:
        return self.cfg.atr_stop_mult

    max_hold = 0  # sem saída por tempo

    def exit_reason(self, row: pd.Series, bars_held: int) -> str | None:
        return "trend_lost" if self.trend_lost(row) else None

    def exit_mask(self, d: pd.DataFrame) -> pd.Series:
        return d["close"] < d["ema_slow"]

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


class MeanReversionStrategy:
    """Compra queda esticada em mercado lateral e sai de volta na média móvel (alvo) ou por tempo."""
    name = "meanrev"
    trailing = False

    def __init__(self, cfg: MeanRevCfg):
        self.cfg = cfg

    @property
    def warmup(self) -> int:
        return self.cfg.ema_trend + 50

    @property
    def stop_mult(self) -> float:
        return self.cfg.atr_stop_mult

    @property
    def max_hold(self) -> int:
        return self.cfg.max_hold_bars

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.cfg
        out = df.copy()
        mid = out["close"].rolling(c.bb_period).mean()
        sd = out["close"].rolling(c.bb_period).std(ddof=0)
        out["bb_mid"], out["bb_low"] = mid, mid - c.bb_std * sd
        out["rsi"] = ind.rsi(out["close"], c.rsi_period)
        out["atr"] = ind.atr(out, c.atr_period)
        out["adx"] = ind.adx(out, c.adx_period).shift(c.adx_lag)  # regime ANTES da queda
        out["ema_trend"] = ind.ema(out["close"], c.ema_trend)
        return out

    _NEED = ("bb_mid", "bb_low", "rsi", "atr", "adx", "ema_trend")

    def entry_mask(self, d: pd.DataFrame) -> pd.Series:
        c = self.cfg
        m = ((d["adx"] <= c.adx_max) & (d["close"] < d["bb_low"]) & (d["rsi"] <= c.rsi_max)
             & (d["close"] > d["ema_trend"] * (1 - c.trend_floor_pct / 100)))
        return m.fillna(False) & d[list(self._NEED)].notna().all(axis=1)

    def entry(self, row: pd.Series) -> EntrySignal | None:
        if not self.entry_mask(row.to_frame().T.astype(float)).iloc[0]:
            return None
        return EntrySignal(stop=float(row["close"] - self.cfg.atr_stop_mult * row["atr"]), atr=float(row["atr"]),
                           reason=f"queda esticada rsi={row['rsi']:.0f} adx={row['adx']:.0f}", strategy=self.name)

    def exit_mask(self, d: pd.DataFrame) -> pd.Series:
        return d["close"] >= d["bb_mid"]

    def exit_reason(self, row: pd.Series, bars_held: int) -> str | None:
        if row["close"] >= row["bb_mid"]:
            return "target"
        return "time" if bars_held >= self.cfg.max_hold_bars else None

    def trail(self, prev_stop: float, highest: float, atr: float) -> float:
        return prev_stop  # stop fixo


def build_strategies(cfg) -> dict:
    out = {}
    if "trend" in cfg.enabled_strategies:
        out["trend"] = TrendStrategy(cfg.strategy)
    if "meanrev" in cfg.enabled_strategies:
        out["meanrev"] = MeanReversionStrategy(cfg.meanrev)
    return out
