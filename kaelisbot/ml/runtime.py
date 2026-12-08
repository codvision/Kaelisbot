"""Uso do meta-modelo ao vivo: pontuação, modo sombra, monitor de deriva e desligamento automático."""
from __future__ import annotations

import logging
import time

import numpy as np

from ..config import Config
from ..store import Store
from .features import build_features
from .meta import _sk, load_model

log = logging.getLogger("kaelisbot.ml")


class MLRuntime:
    def __init__(self, cfg: Config, store: Store, strategy: str, art: dict | None = None):
        self.cfg, self.store, self.strategy = cfg, store, strategy
        self.art = art
        if self.art is None and cfg.ml.mode != "off":
            try:
                self.art = load_model(cfg, strategy)
            except Exception as e:  # noqa: BLE001
                log.warning("ML: não consegui carregar o modelo (%s); seguindo só com regras", type(e).__name__)
        self._k = f"ml:{strategy}"

    # ---- estado ----
    @property
    def available(self) -> bool:
        return self.art is not None and not self.store.get(f"{self._k}:disabled")

    def effective_mode(self, now: float | None = None) -> str:
        """active só vale com modelo aprovado no CV E >= shadow_min_days em sombra; senão rebaixa para shadow."""
        mode = self.cfg.ml.mode
        if mode == "off" or not self.available:
            return "off"
        if mode == "active":
            start = self.store.get(f"{self._k}:shadow_start")
            days = ((now or time.time()) - start) / 86400 if start else 0
            if not self.art.get("approved") or days < self.cfg.ml.shadow_min_days:
                return "shadow"
        return mode

    def disable(self, reason: str) -> None:
        self.store.set(f"{self._k}:disabled", reason)
        log.warning("ML %s desligado: %s", self.strategy, reason)

    # ---- pontuação ----
    def score(self, df, ref_df, now: float | None = None) -> float | None:
        try:
            f = build_features(df, ref_df, self.cfg, self.art.get("regime_model")).iloc[-1]
            x = f[self.art["features"]].to_numpy(dtype=float)
            if np.isnan(x).any():
                return None
            p = float(self.art["pipeline"].predict_proba(x.reshape(1, -1))[0, 1])
        except Exception as e:  # noqa: BLE001
            log.warning("ML: falha ao pontuar (%s)", type(e).__name__)
            return None
        if self.store.get(f"{self._k}:shadow_start") is None:
            self.store.set(f"{self._k}:shadow_start", now or time.time())
        hist = self.store.get(f"{self._k}:feat", [])[-(self.cfg.ml.drift_window * 2 - 1):]
        self.store.set(f"{self._k}:feat", hist + [x.tolist()])
        return p

    def record_outcome(self, p: float, win: bool) -> None:
        out = self.store.get(f"{self._k}:out", [])[-199:]
        self.store.set(f"{self._k}:out", out + [[p, int(win)]])

    # ---- saúde ----
    def check_health(self) -> str | None:
        w = self.cfg.ml.drift_window
        feats = self.store.get(f"{self._k}:feat", [])
        if len(feats) >= w:
            recent = np.array(feats[-w:], dtype=float).mean(axis=0)
            mu = np.array([self.art["train_mean"][n] for n in self.art["features"]])
            sd = np.array([self.art["train_std"][n] for n in self.art["features"]])
            if (np.abs(recent - mu) / sd > 1.5).mean() >= 0.25:
                return "deriva das features em relação ao treino"
        out = self.store.get(f"{self._k}:out", [])
        if len(out) >= w:
            p, y = np.array(out[-w * 2:]).T
            if len(set(y)) == 2:
                auc = float(_sk()[3](y, p))
                if auc < 0.45:
                    return f"AUC real caiu para {auc:.2f}"
        return None

    def report(self) -> dict:
        out = np.array(self.store.get(f"{self._k}:out", [])).reshape(-1, 2)
        start = self.store.get(f"{self._k}:shadow_start")
        r = {"modelo": bool(self.art), "aprovado_cv": bool(self.art and self.art.get("approved")),
             "desligado": self.store.get(f"{self._k}:disabled"),
             "dias_em_sombra": round((time.time() - start) / 86400, 1) if start else 0, "resultados": len(out)}
        if len(out) >= 10 and self.art:
            thr = self.art["threshold"]
            hi, lo = out[out[:, 0] >= thr], out[out[:, 0] < thr]
            r["acerto_p>=limiar_%"] = round(float(hi[:, 1].mean() * 100), 1) if len(hi) else None
            r["acerto_p<limiar_%"] = round(float(lo[:, 1].mean() * 100), 1) if len(lo) else None
            if len(set(out[:, 1])) == 2:
                r["auc_real"] = round(float(_sk()[3](out[:, 1], out[:, 0])), 3)
        return r
