import json
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from kaelisbot.config import config_from_dict
from kaelisbot.ml import meta
from kaelisbot.ml.features import FEATURES, build_features
from kaelisbot.ml.runtime import MLRuntime
from tests.conftest import make_trend
from tests.test_engine import build, force_entry_df
from tests.test_phase0 import enter


def synth(n=400, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    score = X["adx"] * 1.0 + rng.normal(0, 1.0, n)
    y = (score > 0).astype(int) if signal else rng.integers(0, 2, n)
    ret = np.where(y == 1, rng.uniform(0.5, 3, n), rng.uniform(-2, -0.2, n))
    X["ts_in"] = np.arange(n) * 36_000_000
    X["ts_out"] = X["ts_in"] + 5 * 3_600_000
    X["ret_pct"], X["y"], X["sym"] = ret, y, "A/USDT"
    return X


@pytest.fixture
def mcfg(tmp_path):
    return config_from_dict({"data_dir": str(tmp_path), "strategy": {"adx_min": 15},
                             "exchanges": {"binance": {"capital": 1000, "symbols": ["BTC/USDT"]}},
                             "ml": {"mode": "shadow", "min_events": 150}})


def test_cv_learns_real_signal_and_rejects_noise(mcfg):
    good = meta.cross_validate(synth(500, signal=True), mcfg)
    assert good["auc_medio"] > 0.7 and good["uplift_medio_pp"] > 0 and good["aprovado"]
    bad = meta.cross_validate(synth(500, seed=3, signal=False), mcfg)
    assert not bad["aprovado"]                       # ruído não pode ser aprovado
    small = meta.cross_validate(synth(60), mcfg)
    assert not small["aprovado"] and not small["checks"][0][1]    # amostra insuficiente


def test_purged_folds_leave_no_overlap_or_leak(mcfg):
    d = synth(300)
    emb = 24 * 3_600_000
    for tr, te in meta.purged_folds(d, 5, emb):
        t0, t1 = d["ts_in"].iloc[te].min(), d["ts_out"].iloc[te].max()
        assert not set(tr) & set(te)
        tr_in, tr_out = d["ts_in"].iloc[tr].to_numpy(), d["ts_out"].iloc[tr].to_numpy()
        assert not ((tr_in <= t1 + emb) & (tr_out >= t0)).any()   # nenhum treino toca teste+embargo


def test_features_are_causal_and_match_live_row(mcfg):
    df = make_trend(900, seed=2, drift=0.001, vol=0.007)
    full = build_features(df, df, mcfg)
    for k in (500, 700, 899):
        cut = build_features(df.iloc[:k + 1].reset_index(drop=True), df.iloc[:k + 1].reset_index(drop=True), mcfg)
        a, b = full.iloc[k][FEATURES].astype(float), cut.iloc[-1][FEATURES].astype(float)
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-6, atol=1e-9, equal_nan=True)


def test_dataset_from_real_strategy_events(mcfg):
    dfs = {"BTC/USDT": make_trend(2500, seed=11, drift=0.0006, vol=0.008),
           "ETH/USDT": make_trend(2500, seed=12, drift=0.0006, vol=0.008)}
    d = meta.build_dataset(dfs, mcfg, "trend")
    assert len(d) > 5 and d[FEATURES].notna().all().all()
    assert (d["ts_out"] > d["ts_in"]).all() and set(d["y"]) <= {0, 1}


def test_save_rejects_worse_retrain_and_logs_registry(mcfg):
    pytest.importorskip("joblib")
    d = synth(400)
    cv = meta.cross_validate(d, mcfg)
    art = meta.train_final(d, mcfg, None, cv, "trend")
    assert meta.save_model(art, mcfg, "trend")
    worse = dict(art, auc_oos=art["auc_oos"] - 0.2)
    assert not meta.save_model(worse, mcfg, "trend")
    assert meta.load_model(mcfg, "trend")["auc_oos"] == art["auc_oos"]
    lines = (meta.model_path(mcfg, "trend").parent / "registry.jsonl").read_text().splitlines()
    assert [json.loads(l)["replaced"] for l in lines] == [True, False]


class Dummy:
    def __init__(self, p): self.p = p
    def predict_proba(self, X): return np.array([[1 - self.p, self.p]] * len(X))


def art(p, approved=True, thr=0.5):
    return {"pipeline": Dummy(p), "features": FEATURES, "regime_model": None, "threshold": thr, "approved": approved,
            "train_mean": {f: 0.0 for f in FEATURES}, "train_std": {f: 1e9 for f in FEATURES}, "auc_oos": 0.6}


def with_ml(cfg, mode, p, approved=True, shadow_days=0):
    df = force_entry_df()
    eng, store, client = build(cfg, df)
    eng.cfg.ml.mode = mode
    rt = MLRuntime(eng.cfg, store, "trend", art=art(p, approved))
    if shadow_days:
        store.set("ml:trend:shadow_start", float(df["ts"].iloc[0]) / 1000 - shadow_days * 86400)   # relógio sintético dos dados
    eng._ml["trend"] = rt
    return eng, store, client, df, rt


def test_shadow_records_but_never_blocks(cfg):
    eng, store, client, df, rt = with_ml(cfg, "shadow", p=0.01)
    pos = enter(eng, store, client, df)                    # p baixíssima, mas shadow não age
    assert pos.ml_p == pytest.approx(0.01)
    eng._close("BTC/USDT", "manual")
    out = store.get("ml:trend:out")
    assert len(out) == 1 and out[0][0] == pytest.approx(0.01)


def test_active_blocks_weak_signals_only_after_shadow_period(cfg):
    eng, store, client, df, rt = with_ml(cfg, "active", p=0.01, shadow_days=0)
    assert rt.effective_mode() == "shadow"                 # sem 8 semanas de sombra: não filtra
    enter(eng, store, client, df)
    eng2, store2, client2, df2, rt2 = with_ml(cfg.__class__(**{**cfg.__dict__, "data_dir": str(cfg.data_path / "y")}),
                                              "active", p=0.01, shadow_days=60)
    assert rt2.effective_mode(float(df2["ts"].iloc[-1]) / 1000) == "active"
    with pytest.raises(AssertionError):
        enter(eng2, store2, client2, df2)                  # p < limiar: barrado
    assert store2.get("ml_skips", 0) >= 1 or (store2.get("ml_skips") or 0) >= 1


def test_unapproved_model_never_goes_active(cfg):
    eng, store, client, df, rt = with_ml(cfg, "active", p=0.99, approved=False, shadow_days=90)
    assert rt.effective_mode() == "shadow"


def test_drift_and_performance_disable_model(cfg):
    eng, store, client, df, rt = with_ml(cfg, "shadow", p=0.9)
    w = cfg.ml.drift_window
    rt.art["train_std"] = {f: 1.0 for f in FEATURES}
    store.set("ml:trend:feat", [[5.0] * len(FEATURES)] * w)           # features muito fora do treino
    assert "deriva" in rt.check_health()
    store.set("ml:trend:feat", [[0.0] * len(FEATURES)] * w)
    assert rt.check_health() is None
    store.set("ml:trend:out", [[0.9, 0], [0.8, 0], [0.7, 0], [0.2, 1], [0.1, 1], [0.3, 1]] * 6)   # modelo invertido
    assert "AUC" in rt.check_health()
    rt.disable("teste")
    assert not rt.available and rt.effective_mode() == "off"
