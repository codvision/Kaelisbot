import numpy as np
import pandas as pd
import pytest

from kaelisbot.config import config_from_dict


def make_trend(n=500, seed=1, drift=0.0015, vol=0.004, start=100.0):
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    open_ = np.concatenate([[start], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)))
    ts = (np.arange(n) * 3600_000 + 1_600_000_000_000).astype("int64")
    return pd.DataFrame({"ts": ts, "open": open_, "high": high, "low": low, "close": close, "volume": rng.uniform(0.5, 1.5, n)})


class FakeClient:
    """Imita o subconjunto de ccxt usado pelo bot."""

    def __init__(self, df, price=None):
        self.df, self.price = df, price
        self.markets = {"BTC/USDT": {"spot": True, "active": True}}

    def load_markets(self): return self.markets
    def market(self, s): return {"base": "BTC", "quote": "USDT", "limits": {"amount": {"min": 0.0001}, "cost": {"min": 5.0}}}
    def amount_to_precision(self, s, a): return str(int(a * 1e5) / 1e5)
    def cost_to_precision(self, s, c): return str(round(c, 2))
    def fetch_ohlcv(self, s, tf, since=None, limit=None):
        return self.df.iloc[-limit:].values.tolist() if limit else self.df.values.tolist()
    def fetch_ticker(self, s):
        p = self.price if self.price is not None else float(self.df["close"].iloc[-1])
        return {"last": p, "bid": p * 0.9999, "ask": p * 1.0001}
    def milliseconds(self): return int(self.df["ts"].iloc[-1]) + 3600_000


@pytest.fixture
def cfg(tmp_path):
    return config_from_dict({
        "data_dir": str(tmp_path),
        "exchanges": {"binance": {"quote": "USDT", "capital": 1000, "symbols": ["BTC/USDT"]}},
        "strategy": {"adx_min": 15},
    })
