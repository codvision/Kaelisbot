"""Risco adaptativo. TODOS os ajustes só REDUZEM o risco (multiplicador <= 1): o bot nunca alavanca o risco
configurado por achar que está "com sorte". Funções puras, usadas igualmente pelo modo real e pelo backtest."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import RiskCfg

VOL_WIN, VOL_SHORT, CORR_WIN = 168, 24, 168


def bars_per_year(tf_seconds: int) -> float:
    return 365 * 86400 / tf_seconds


def vol_series(close: pd.Series, window: int, bpy: float) -> pd.Series:
    """Volatilidade realizada anualizada, em %."""
    return np.log(close).diff().rolling(window).std() * math.sqrt(bpy) * 100


def vol_mult(vol_pct: float, r: RiskCfg) -> float:
    """Alvo de volatilidade: mercado mais volátil que o alvo -> menos risco (nunca mais que 1x)."""
    if r.vol_target_annual_pct <= 0 or vol_pct is None or math.isnan(vol_pct) or vol_pct <= 0:
        return 1.0
    return float(min(1.0, max(r.vol_mult_min, r.vol_target_annual_pct / vol_pct)))


def regime_mult(close: float, ema_trend: float, r: RiskCfg) -> float:
    """Referência (ex.: BTC) abaixo da média longa = mercado de baixa -> risco reduzido."""
    if math.isnan(ema_trend):
        return 1.0
    return 1.0 if close >= ema_trend else r.bear_risk_mult


def vol_spike(short_vol: float, long_vol: float, r: RiskCfg) -> bool:
    """Volatilidade de curto prazo explodiu vs. a normal: pausa entradas."""
    if r.vol_spike_ratio <= 0 or any(math.isnan(x) or x <= 0 for x in (short_vol, long_vol)):
        return False
    return short_vol / long_vol >= r.vol_spike_ratio


def streak_mult(pnls: list[float], r: RiskCfg) -> float:
    """Sequência de perdas recentes -> risco reduzido até a próxima vitória."""
    if r.loss_streak_n <= 0:
        return 1.0
    n = 0
    for p in reversed(pnls):
        if p < 0:
            n += 1
        else:
            break
    return r.loss_streak_mult if n >= r.loss_streak_n else 1.0


def kelly_mult(pnls: list[float], r: RiskCfg) -> float:
    """Kelly fracionado: se a vantagem medida for fraca/negativa, reduz o risco. Nunca aumenta além do configurado."""
    if r.kelly_fraction <= 0 or len(pnls) < r.kelly_min_trades:
        return 1.0
    a = np.array(pnls[-200:], dtype=float)
    wins, losses = a[a > 0], a[a <= 0]
    if len(wins) == 0:
        return r.kelly_floor
    if len(losses) == 0:
        return 1.0
    p, b = len(wins) / len(a), wins.mean() / abs(losses.mean())
    f = p - (1 - p) / b                       # Kelly cheio (fração do capital por unidade de perda)
    target = r.kelly_fraction * f * 100       # em % do capital
    return float(min(1.0, max(r.kelly_floor, target / r.risk_per_trade_pct)))


def log_returns(close: np.ndarray, n: int = CORR_WIN) -> np.ndarray:
    c = np.asarray(close, dtype=float)[-(n + 1):]
    return np.diff(np.log(c))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n < 30:
        return 0.0
    x, y = a[-n:], b[-n:]
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def strategy_weight(name: str, pnls: list[float], r: RiskCfg) -> float:
    """Alocação por desempenho recente (piso e teto): peso em [floor, 1]. Nunca > 1."""
    if len(pnls) < r.weight_min_trades:
        return 1.0 if name == "trend" else r.new_strategy_weight   # a base já validada vs. a recém-chegada
    return 1.0 if sum(pnls[-r.weight_window:]) > 0 else r.weight_floor
