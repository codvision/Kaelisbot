"""Features (causais) para o meta-modelo. O MESMO código gera as features do treino (todas as barras) e do ao vivo
(última barra), então não há divergência entre treino e produção."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import adaptive as ad
from ..config import Config
from ..strategy import TrendStrategy

BASE = ["rsi", "adx", "atr_pct", "dist_slow_atr", "dist_trend_pct", "breakout_atr", "bb_z", "vol", "vol_ratio",
        "ret_1", "ret_6", "ret_24", "vol_z", "hour_sin", "hour_cos", "ref_regime", "ref_vol"]
N_REGIMES = 3
FEATURES = BASE + [f"reg{i}" for i in range(N_REGIMES)]


def ref_state(ref_df: pd.DataFrame, cfg: Config, tf_seconds: int) -> pd.DataFrame:
    """Estado do mercado de referência (BTC): vol anualizada e distância à média longa."""
    st = TrendStrategy(cfg.strategy)
    d = st.prepare(ref_df)
    bpy = ad.bars_per_year(tf_seconds)
    out = pd.DataFrame({"ts": d["ts"], "ref_regime": d["close"] / d["ema_trend"] - 1,
                        "ref_vol": ad.vol_series(d["close"], ad.VOL_WIN, bpy) / 100})
    return out.set_index("ts")


def build_features(df: pd.DataFrame, ref_df: pd.DataFrame, cfg: Config, regime_model=None, tf_seconds: int = 3600) -> pd.DataFrame:
    st = TrendStrategy(cfg.strategy)
    d = st.prepare(df).reset_index(drop=True)
    bpy = ad.bars_per_year(tf_seconds)
    c = d["close"]
    f = pd.DataFrame(index=d.index)
    f["rsi"], f["adx"] = d["rsi"], d["adx"]
    f["atr_pct"] = d["atr"] / c * 100
    f["dist_slow_atr"] = (c - d["ema_slow"]) / d["atr"]
    f["dist_trend_pct"] = (c / d["ema_trend"] - 1) * 100
    f["breakout_atr"] = (c - d["don_high"]) / d["atr"]
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    f["bb_z"] = (c - mid) / sd.replace(0, np.nan)
    f["vol"] = ad.vol_series(c, ad.VOL_WIN, bpy) / 100
    f["vol_ratio"] = ad.vol_series(c, ad.VOL_SHORT, bpy) / ad.vol_series(c, ad.VOL_WIN, bpy)
    lc = np.log(c)
    f["ret_1"], f["ret_6"], f["ret_24"] = lc.diff(1), lc.diff(6), lc.diff(24)
    v = df["volume"].reset_index(drop=True)
    f["vol_z"] = (v - v.rolling(48).mean()) / v.rolling(48).std().replace(0, np.nan)
    hour = (d["ts"] // 3_600_000) % 24
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    rs = ref_state(ref_df, cfg, tf_seconds)
    aligned = rs.reindex(d["ts"].to_numpy(), method="ffill")  # só passado: ffill nunca olha adiante
    f["ref_regime"], f["ref_vol"] = aligned["ref_regime"].to_numpy(), aligned["ref_vol"].to_numpy()
    for i in range(N_REGIMES):
        f[f"reg{i}"] = 0.0
    if regime_model is not None:
        ok = f[["ref_vol", "ref_regime"]].notna().all(axis=1)
        if ok.any():
            lab = regime_model.predict(f.loc[ok, ["ref_vol", "ref_regime"]].to_numpy())
            for i in range(N_REGIMES):
                f.loc[ok, f"reg{i}"] = (lab == i).astype(float)
    f.insert(0, "ts", d["ts"])
    return f
