"""Meta-labeling: dataset de eventos, validação purged/embargoed por tempo, treino, avaliação e artefato."""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import prepare_all, run_portfolio
from ..config import Config
from .features import FEATURES, build_features


def _sk():
    try:
        import joblib
        from sklearn.cluster import KMeans
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("ML opcional: pip install -r requirements-ml.txt") from e
    return joblib, KMeans, LogisticRegression, roc_auc_score, make_pipeline, StandardScaler


# ---------------- eventos ----------------
def collect_events(dfs: dict[str, pd.DataFrame], cfg: Config, strategy: str) -> list[dict]:
    """Resultado de CADA sinal da estratégia, isolado (sem limites de carteira nem disjuntores adaptativos),
    para rotular 'esse sinal deu certo?'. Custos e saídas são os do backtest."""
    raw = dataclasses.replace(
        cfg, enabled_strategies=[strategy],
        risk=dataclasses.replace(cfg.risk, cooldown_minutes=0, loss_streak_n=0, kelly_fraction=0.0, vol_spike_ratio=0.0,
                                 vol_target_annual_pct=0.0, bear_risk_mult=1.0, max_daily_loss_pct=50.0, max_drawdown_pct=90.0,
                                 max_open_positions=1, new_strategy_weight=1.0, weight_floor=1.0))
    events = []
    for sym, df in dfs.items():
        res = run_portfolio(prepare_all({sym: df}, raw), raw, 1000.0)
        for t in res.trades:
            if t["reason"] != "halt":
                events.append({**t, "sym": sym})
    return events


def build_dataset(dfs: dict[str, pd.DataFrame], cfg: Config, strategy: str, regime_model=None, ref_sym: str | None = None):
    ref_sym = ref_sym or (cfg.risk.reference_symbol if cfg.risk.reference_symbol in dfs else next(iter(dfs)))
    events = collect_events(dfs, cfg, strategy)
    feats = {s: build_features(df, dfs[ref_sym], cfg, regime_model) for s, df in dfs.items()}
    rows = []
    for e in events:
        f = feats[e["sym"]]
        k = e["i_in"] - 1                      # barra do SINAL (a entrada ocorre na abertura da seguinte)
        if k < 0:
            continue
        rows.append({**{n: f.at[k, n] for n in FEATURES}, "ts_in": e["ts_in"], "ts_out": e["ts_out"],
                     "ret_pct": e["ret_pct"], "y": int(e["ret_pct"] > 0), "sym": e["sym"]})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d = d.dropna(subset=FEATURES).sort_values("ts_in").reset_index(drop=True)
    return d


def fit_regime(dfs: dict[str, pd.DataFrame], cfg: Config, ref_sym: str):
    """Detecção de regime: k-means em (vol, distância à média longa) da referência."""
    _, KMeans, *_ = _sk()
    from .features import N_REGIMES, ref_state
    rs = ref_state(dfs[ref_sym], cfg, 3600).dropna()
    if len(rs) < 200:
        return None
    return KMeans(n_clusters=N_REGIMES, n_init=10, random_state=0).fit(rs[["ref_vol", "ref_regime"]].to_numpy())


# ---------------- validação purged/embargoed ----------------
def purged_folds(d: pd.DataFrame, k: int, embargo_ms: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds contíguos no tempo. Treino exclui qualquer trade cuja janela [ts_in, ts_out] toque a do teste
    (purge) e os que ocorrem dentro do embargo logo depois do teste."""
    n = len(d)
    edges = np.linspace(0, n, k + 1, dtype=int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        test = np.arange(a, b)
        if len(test) == 0:
            continue
        t0, t1 = d["ts_in"].iloc[a], d["ts_out"].iloc[a:b].max()
        keep = ~((d["ts_in"] <= t1 + embargo_ms) & (d["ts_out"] >= t0))
        out.append((np.where(keep.to_numpy())[0], test))
    return out


def _model(C: float = 0.3):
    _, _, LR, _, make_pipeline, SS = _sk()
    return make_pipeline(SS(), LR(C=C, max_iter=2000))


def cross_validate(d: pd.DataFrame, cfg: Config) -> dict:
    *_, auc_fn, _, _ = _sk()
    m = cfg.ml
    folds = purged_folds(d, m.folds, m.embargo_bars * 3_600_000)
    aucs, uplifts, kept_fracs, rows = [], [], [], []
    for tr, te in folds:
        if len(tr) < 30 or d["y"].iloc[tr].nunique() < 2 or d["y"].iloc[te].nunique() < 2:
            continue
        mdl = _model().fit(d[FEATURES].iloc[tr].to_numpy(), d["y"].iloc[tr].to_numpy())
        p = mdl.predict_proba(d[FEATURES].iloc[te].to_numpy())[:, 1]
        thr = float(d["y"].iloc[tr].mean() + m.margin)         # limiar fixado SÓ com dados de treino
        aucs.append(float(auc_fn(d["y"].iloc[te], p)))
        keep = p >= thr
        ret = d["ret_pct"].iloc[te].to_numpy()
        base = float(ret.mean())
        filt = float(ret[keep].mean()) if keep.sum() >= 3 else float("nan")
        uplifts.append(filt - base if not np.isnan(filt) else float("nan"))
        kept_fracs.append(float(keep.mean()))
        rows.append({"treino": len(tr), "teste": len(te), "auc": round(aucs[-1], 3), "mantidos_%": round(keep.mean() * 100, 1),
                     "exp_base_%": round(base, 3), "exp_filtrada_%": round(filt, 3) if not np.isnan(filt) else None})
    valid = [u for u in uplifts if not np.isnan(u)]
    res = {"folds": rows, "auc_medio": round(float(np.mean(aucs)), 3) if aucs else 0.0,
           "uplift_medio_pp": round(float(np.mean(valid)), 3) if valid else 0.0,
           "folds_melhores_%": round(float(np.mean([u > 0 for u in valid]) * 100), 1) if valid else 0.0,
           "mantidos_medio_%": round(float(np.mean(kept_fracs) * 100), 1) if kept_fracs else 0.0, "n_eventos": len(d)}
    checks = [("eventos suficientes", len(d) >= m.min_events, f"{len(d)} (mín. {m.min_events})"),
              ("AUC fora da amostra >= 0.55", res["auc_medio"] >= 0.55, str(res["auc_medio"])),
              ("expectativa filtrada > base", res["uplift_medio_pp"] > 0, f"{res['uplift_medio_pp']} pp"),
              (">= 60% dos folds melhoram", res["folds_melhores_%"] >= 60, f"{res['folds_melhores_%']}%"),
              ("mantém >= 30% dos sinais", res["mantidos_medio_%"] >= 30, f"{res['mantidos_medio_%']}%")]
    res["checks"], res["aprovado"] = checks, all(ok for _, ok, _ in checks)
    return res


# ---------------- artefato ----------------
def train_final(d: pd.DataFrame, cfg: Config, regime_model, cv: dict, strategy: str) -> dict:
    mdl = _model().fit(d[FEATURES].to_numpy(), d["y"].to_numpy())
    base = float(d["y"].mean())
    return {"pipeline": mdl, "features": FEATURES, "regime_model": regime_model, "base_rate": base,
            "threshold": base + cfg.ml.margin, "train_mean": d[FEATURES].mean().to_dict(), "train_std": d[FEATURES].std().replace(0, 1).to_dict(),
            "trained_at": time.time(), "n": len(d), "auc_oos": cv["auc_medio"], "approved": bool(cv["aprovado"]), "strategy": strategy}


def model_path(cfg: Config, strategy: str) -> Path:
    p = Path(cfg.data_dir) / cfg.ml.model_dir
    p.mkdir(parents=True, exist_ok=True)
    return p / f"meta_{strategy}.joblib"


def save_model(art: dict, cfg: Config, strategy: str) -> bool:
    """Salva; se já há modelo, só substitui se o novo não for pior (AUC OOS) que `max_auc_drop`. Registra tudo."""
    joblib = _sk()[0]
    path = model_path(cfg, strategy)
    reg = path.parent / "registry.jsonl"
    replaced, reason = True, "novo"
    if path.exists():
        old = joblib.load(path)
        if art["auc_oos"] < old.get("auc_oos", 0) - cfg.ml.max_auc_drop:
            replaced, reason = False, f"AUC {art['auc_oos']} pior que o atual {old.get('auc_oos')}"
        else:
            reason = "retreino aceito"
    if replaced:
        joblib.dump(art, path)
    with reg.open("a") as f:
        f.write(json.dumps({"ts": time.time(), "strategy": strategy, "n": art["n"], "auc_oos": art["auc_oos"],
                            "approved": art["approved"], "replaced": replaced, "motivo": reason}) + "\n")
    return replaced


def load_model(cfg: Config, strategy: str) -> dict | None:
    path = model_path(cfg, strategy)
    return _sk()[0].load(path) if path.exists() else None
